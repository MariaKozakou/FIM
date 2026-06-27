function debug_actor_output()
%DEBUG_ACTOR_OUTPUT  Check what the trained actor actually outputs.
% Run this after training to diagnose geometry learning.

cfg = FIM_DDPG_default_config();
if ~isfile(cfg.AgentFile)
    error('Missing %s. Run train_FIM_DDPG_classic first.', cfg.AgentFile);
end
S = load(cfg.AgentFile, 'agent');

% Generate a test scenario
scenario = generate_FIM_scenario(cfg, 99999);
y = 0.5 * cfg.zeta * ones(cfg.N, 1);
p = (cfg.Pt / cfg.K) * ones(cfg.K, 1);
[H0, B0] = FIM_channel_and_RZF(y, scenario, cfg);
hRef = max(norm(H0,'fro'), realmin);
obs  = FIM_DDPG_observation(0, p, y, H0, cfg, hRef);

action = get_DDPG_action_compat(S.agent, obs);
uGeo = action(cfg.K+1:end);  % geometry part of action

fprintf('Geometry action (raw tanh outputs):\n');
fprintf('  min=%.4f  max=%.4f  mean=%.4f  std=%.4f\n', ...
    min(uGeo), max(uGeo), mean(uGeo), std(uGeo));
fprintf('  => delta_y range: [%.4f, %.4f] * zeta\n', ...
    min(uGeo)*cfg.maxGeometryStepFraction, ...
    max(uGeo)*cfg.maxGeometryStepFraction);

uPow = action(1:cfg.K);
fprintf('Power action (raw tanh outputs):\n');
fprintf('  min=%.4f  max=%.4f  mean=%.4f  std=%.4f\n', ...
    min(uPow), max(uPow), mean(uPow), std(uPow));

% Simulate one full rollout and print per-step rates
fprintf('\nRollout rates (60 steps):\n');
rates_over_time = zeros(60,1);
for t = 1:60
    obs  = FIM_DDPG_observation(0, p, y, H0, cfg, hRef);
    act  = get_DDPG_action_compat(S.agent, obs);
    [p, y] = decode_FIM_DDPG_action(act, y, cfg);
    [H0, B0] = FIM_channel_and_RZF(y, scenario, cfg);
    [R,~,~] = sum_rate(H0, B0, p, cfg.sigma2);
    rates_over_time(t) = R;
    if mod(t,10)==0
        fprintf('  step %2d: R=%.4f  y_mean=%.4f  y_std=%.4f\n', ...
            t, R, mean(y), std(y));
    end
end
fprintf('  Max rate achieved: %.4f\n', max(rates_over_time));

% Compare with AO from same start
opts.y0 = 0.5*cfg.zeta*ones(cfg.N,1);
opts.p0 = (cfg.Pt/cfg.K)*ones(cfg.K,1);
opts.maxAO = 20; opts.verbose = false;
ao = AO_FIM_sumrate(scenario.x_n, scenario.z_n, scenario.theta, ...
    scenario.phi, scenario.coe_true, cfg.Pt, cfg.sigma2, cfg.zeta, opts);
fprintf('AO (20 iter) rate: %.4f\n', ao.sumRate);
fprintf('AO final y_mean=%.4f  y_std=%.4f\n', mean(ao.y), std(ao.y));
end
