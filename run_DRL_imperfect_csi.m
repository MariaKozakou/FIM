function result = run_DRL_imperfect_csi(agent, scenario, cfg, rho_e, nSteps)
%RUN_DRL_IMPERFECT_CSI  DRL rollout under imperfect CSI.
%
% Matches the training setup exactly:
%   - H_obs (noisy): channel feature in observation + water-filling power
%   - Gradient: computed from H_true (reliable direction)
%   - Performance: evaluated on H_true

if nargin < 5 || isempty(nSteps)
    nSteps = 3 * cfg.maxStepsPerEpisode;
end

alpha = cfg.K * cfg.sigma2 / max(cfg.Pt, eps);
y = 0.5 * cfg.zeta * ones(cfg.N, 1);

% Initial true and noisy channels.
H_true = Y2channel(scenario.x_n, y, scenario.z_n, ...
    scenario.theta, scenario.phi, scenario.coe_true);
H_obs  = add_csi_noise(H_true, rho_e);
B_obs  = RZF_directions(H_obs, alpha);
B_true = RZF_directions(H_true, alpha);

p = waterfilling_power(H_obs, B_obs, cfg.Pt, cfg.sigma2, cfg.wfIter);
[R0, sinr0, rates0] = sum_rate(H_true, B_true, p, cfg.sigma2);

if cfg.useFixedChannelNorm
    hRef = max(norm(H_obs,'fro'), realmin);
else
    hRef = [];
end

% True gradient (same as training).
gradY = compute_geometry_gradient(y, p, scenario, cfg);

bestR = R0; bestP = p; bestY = y;
prevReward = 0;

tStart = tic;
for t = 1:nSteps
    obs    = FIM_DDPG_observation(prevReward, p, y, H_obs, cfg, hRef, gradY);
    action = get_DDPG_action_compat(agent, obs);
    [~, y] = decode_FIM_DDPG_action(action, y, cfg, gradY);

    % Update channels.
    H_true = Y2channel(scenario.x_n, y, scenario.z_n, ...
        scenario.theta, scenario.phi, scenario.coe_true);
    H_obs  = add_csi_noise(H_true, rho_e);
    B_obs  = RZF_directions(H_obs, alpha);
    B_true = RZF_directions(H_true, alpha);

    % Power from noisy estimate.
    p = waterfilling_power(H_obs, B_obs, cfg.Pt, cfg.sigma2, cfg.wfIter);

    % Evaluate TRUE performance.
    [R_true, sinr, rates] = sum_rate(H_true, B_true, p, cfg.sigma2);
    if ~isfinite(R_true), R_true = bestR; end

    % Reward as in training (based on true R).
    r = (R_true - R0) / cfg.rewardScale;
    prevReward = min(max(r, -cfg.rewardClip), cfg.rewardClip);

    % True gradient for next step.
    gradY = compute_geometry_gradient(y, p, scenario, cfg);

    if R_true > bestR
        bestR = R_true; bestP = p; bestY = y;
        bestSinr = sinr; bestRates = rates;
    end
end
runtime = toc(tStart);

result.sumRate     = bestR;
result.p           = bestP;
result.y           = bestY;
result.initialRate = R0;
result.runtime     = runtime;
end
