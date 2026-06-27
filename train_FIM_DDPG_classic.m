function [agent, trainingStats, cfg] = train_FIM_DDPG_classic()
%TRAIN_FIM_DDPG_CLASSIC  Train the TD3-FIM controller (v5).
%
% The algorithm is now TD3 (rlTD3Agent) instead of DDPG (rlDDPGAgent).
% The environment, observation, action space, and reward are unchanged.
% Only the learning algorithm changes to fix Q-overestimation/policy collapse.

cfg = FIM_DDPG_default_config();

if isfile(cfg.AgentFile)
    [folder, name, ext] = fileparts(cfg.AgentFile);
    if strlength(folder) == 0, folder = pwd; end
    stamp      = string(datetime('now', 'Format', 'yyyyMMdd_HHmmss'));
    backupFile = fullfile(folder, name + "_backup_" + stamp + ext);
    movefile(cfg.AgentFile, backupFile);
    fprintf('Previous agent moved to %s\n', backupFile);
end

assert(exist('rlTD3Agent', 'file') == 2, ...
    ['Reinforcement Learning Toolbox with rlTD3Agent is required. ' ...
     'Available since R2022a.']);

[env, obsInfo, actInfo] = create_FIM_DDPG_environment(cfg);
agent = create_FIM_DDPG_agent(obsInfo, actInfo, cfg);  % now returns TD3 agent

fprintf('Agent type: %s\n', class(agent));
fprintf('Observer dim: %d  Action dim: %d\n', ...
    obsInfo.Dimension(1), actInfo.Dimension(1));
fprintf('Geometry mode: %s\n', cfg.geometryActionMode);
fprintf('Power mode: %s\n', cfg.powerMode);
fprintf('Action dim: %d\n', actInfo.Dimension(1));
if isfield(cfg,'maxGeometryStep')
    fprintf('Max geometry step: %.4f (= zeta)\n', cfg.maxGeometryStep);
elseif isfield(cfg,'maxGeometryStepFraction')
    fprintf('Max geometry step: %.1f%% of zeta\n', cfg.maxGeometryStepFraction*100);
end

trainOpts = rlTrainingOptions;
trainOpts.MaxEpisodes              = cfg.MaxEpisodes;
trainOpts.MaxStepsPerEpisode       = cfg.maxStepsPerEpisode;
trainOpts.ScoreAveragingWindowLength = cfg.ScoreAveragingWindowLength;
trainOpts.Verbose                  = cfg.Verbose;
trainOpts.Plots                    = cfg.Plots;
trainOpts.UseParallel              = cfg.UseParallel;
trainOpts.StopTrainingCriteria     = "EpisodeCount";
trainOpts.StopTrainingValue        = cfg.MaxEpisodes;
trainOpts.SaveAgentCriteria        = "EpisodeFrequency";
trainOpts.SaveAgentValue           = 500;
trainOpts.SaveAgentDirectory       = cfg.SaveAgentDirectory;

trainingStats = train(agent, env, trainOpts);
save(cfg.AgentFile, 'agent', 'trainingStats', 'cfg', '-v7.3');
fprintf('\nSaved TD3 agent to %s\n', cfg.AgentFile);
end
