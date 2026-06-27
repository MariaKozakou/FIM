function agent = create_FIM_DDPG_agent(obsInfo, actInfo, cfg)
%CREATE_FIM_DDPG_AGENT  Create a TD3 agent for FIM sum-rate maximisation.
%
% WHY TD3 INSTEAD OF DDPG:
%   The training curve showed Q0 rising to ~30 at ep.1000 then collapsing
%   while actual rewards stayed flat at ~10.  This is Q-value overestimation
%   causing policy collapse — the standard failure mode of DDPG.
%
%   TD3 (Twin Delayed Deep Deterministic Policy Gradient, Fujimoto 2018)
%   fixes this with three mechanisms:
%     1) Twin critics: train two Q-networks, take min(Q1,Q2) for targets.
%        This directly prevents upward bias in Q estimates.
%     2) Delayed actor updates: update actor every d=2 critic steps.
%        The critic must stabilise before the actor gradient is meaningful.
%     3) Target policy smoothing: add clipped noise to target actions.
%        Prevents the actor from exploiting narrow Q-function peaks.
%
%   MATLAB's rlTD3Agent implements all three natively.

obsDim = obsInfo.Dimension(1);
actDim = actInfo.Dimension(1);

% ------------------------------------------------------------------ Actor
actorNet = [
    featureInputLayer(obsDim, 'Normalization', 'none', 'Name', 'obs')
    fullyConnectedLayer(256, 'Name', 'fc1', ...
        'WeightsInitializer', 'he', 'BiasInitializer', 'zeros')
    layerNormalizationLayer('Name', 'ln1')
    leakyReluLayer(0.1, 'Name', 'lrelu1')
    fullyConnectedLayer(256, 'Name', 'fc2', ...
        'WeightsInitializer', 'he', 'BiasInitializer', 'zeros')
    layerNormalizationLayer('Name', 'ln2')
    leakyReluLayer(0.1, 'Name', 'lrelu2')
    fullyConnectedLayer(actDim, 'Name', 'fcOut', ...
        'WeightsInitializer', 'he', 'BiasInitializer', 'zeros')
    tanhLayer('Name', 'actOut')
];

actor = rlContinuousDeterministicActor( ...
    actorNet, obsInfo, actInfo, ...
    'ObservationInputNames', {'obs'});

% ----------------------------------------------------------------- Critics
% TD3 uses TWO independent critics; we build them with identical architecture
% but separate parameters (MATLAB creates separate copies internally).
criticNet = buildCriticNet(obsDim, actDim);

critic1 = rlQValueFunction(criticNet, obsInfo, actInfo, ...
    'ObservationInputNames', {'obs'}, 'ActionInputNames', {'act'});
critic2 = rlQValueFunction(criticNet, obsInfo, actInfo, ...
    'ObservationInputNames', {'obs'}, 'ActionInputNames', {'act'});

% ---------------------------------------------------------- TD3 options
agentOpts = rlTD3AgentOptions;
agentOpts.SampleTime                              = 1;
agentOpts.DiscountFactor                          = cfg.DiscountFactor;
agentOpts.ExperienceBufferLength                  = cfg.ExperienceBufferLength;
agentOpts.MiniBatchSize                           = cfg.MiniBatchSize;
agentOpts.TargetSmoothFactor                      = cfg.TargetSmoothFactor;

% Delayed actor update: update actor every 2 critic steps.
agentOpts.PolicyUpdateFrequency                   = 2;

% Target policy smoothing: noise added to target actions.
% std=0.1 on [-1,1] action scale = 2.5% of zeta per step of smoothing.
agentOpts.TargetPolicySmoothModel.StandardDeviation = 0.10;
agentOpts.TargetPolicySmoothModel.StandardDeviationDecayRate = 0;
agentOpts.TargetPolicySmoothModel.StandardDeviationMin = 0.10;

agentOpts.ActorOptimizerOptions.LearnRate         = cfg.ActorLearnRate;
agentOpts.ActorOptimizerOptions.GradientThreshold = 1;
agentOpts.CriticOptimizerOptions(1).LearnRate     = cfg.CriticLearnRate;
agentOpts.CriticOptimizerOptions(1).GradientThreshold = 1;
agentOpts.CriticOptimizerOptions(2).LearnRate     = cfg.CriticLearnRate;
agentOpts.CriticOptimizerOptions(2).GradientThreshold = 1;

% Exploration noise (applied during training, disabled at test time).
agentOpts.ExplorationModel.StandardDeviation           = cfg.ExplorationStd;
agentOpts.ExplorationModel.StandardDeviationDecayRate  = cfg.ExplorationDecay;
agentOpts.ExplorationModel.StandardDeviationMin        = cfg.ExplorationStdMin;

agent = rlTD3Agent(actor, [critic1, critic2], agentOpts);
end

function g = buildCriticNet(obsDim, actDim)
%BUILDCRITICNET  Shared critic architecture (called twice for twin critics).
obsEnc = [
    featureInputLayer(obsDim, 'Normalization', 'none', 'Name', 'obs')
    fullyConnectedLayer(256, 'Name', 'obsFC1', ...
        'WeightsInitializer', 'he', 'BiasInitializer', 'zeros')
    leakyReluLayer(0.1, 'Name', 'obsLReLU1')
    fullyConnectedLayer(128, 'Name', 'obsFC2', ...
        'WeightsInitializer', 'he', 'BiasInitializer', 'zeros')
    leakyReluLayer(0.1, 'Name', 'obsLReLU2')
];
actEnc = [
    featureInputLayer(actDim, 'Normalization', 'none', 'Name', 'act')
    fullyConnectedLayer(128, 'Name', 'actFC1', ...
        'WeightsInitializer', 'he', 'BiasInitializer', 'zeros')
    leakyReluLayer(0.1, 'Name', 'actLReLU1')
];
joint = [
    concatenationLayer(1, 2, 'Name', 'cat')
    layerNormalizationLayer('Name', 'catLN')
    leakyReluLayer(0.1, 'Name', 'catLReLU')
    fullyConnectedLayer(256, 'Name', 'jFC1', ...
        'WeightsInitializer', 'he', 'BiasInitializer', 'zeros')
    layerNormalizationLayer('Name', 'jLN1')
    leakyReluLayer(0.1, 'Name', 'jLReLU1')
    fullyConnectedLayer(128, 'Name', 'jFC2', ...
        'WeightsInitializer', 'he', 'BiasInitializer', 'zeros')
    layerNormalizationLayer('Name', 'jLN2')
    leakyReluLayer(0.1, 'Name', 'jLReLU2')
    fullyConnectedLayer(1, 'Name', 'qval', ...
        'WeightsInitializer', 'he', 'BiasInitializer', 'zeros')
];
g = layerGraph(obsEnc);
g = addLayers(g, actEnc);
g = addLayers(g, joint);
g = connectLayers(g, 'obsLReLU2', 'cat/in1');
g = connectLayers(g, 'actLReLU1', 'cat/in2');
end
