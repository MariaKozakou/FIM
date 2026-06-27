function [nextObservation, reward, isDone, info] = FIM_DDPG_step(action, info)
%FIM_DDPG_STEP  TD3 step: noisy H in observation, true gradient.
%
% IMPERFECT CSI STRATEGY:
%   - H_obs (noisy): used for water-filling power and as channel feature in obs
%   - H_true: used for gradient computation and reward evaluation
%
% Why: the noisy gradient has SNR << 1 (noise 11x larger than signal),
% making it useless as a learning signal. The robustness to CSI noise
% comes from learning to map noisy H → good geometry, not from noisy gradients.
% The gradient remains computed from H_true to preserve its directional value.

cfg   = info.cfg;
rho_e = info.rho_e;
alpha = cfg.K * cfg.sigma2 / max(cfg.Pt, eps);

% Decode geometry (uses true gradient from previous step).
[~, y] = decode_FIM_DDPG_action(action, info.y, cfg, info.gradY);

% True channel at new geometry.
H_true = Y2channel(info.scenario.x_n, y, info.scenario.z_n, ...
    info.scenario.theta, info.scenario.phi, info.scenario.coe_true);
B_true = RZF_directions(H_true, alpha);

% Noisy channel — what the agent observes.
H_obs = add_csi_noise(H_true, rho_e);
B_obs = RZF_directions(H_obs, alpha);

% Power from NOISY estimate (agent uses H_obs, not H_true).
p = waterfilling_power(H_obs, B_obs, cfg.Pt, cfg.sigma2, cfg.wfIter);

% Reward on TRUE channel.
[R_true, sinr, rates] = sum_rate(H_true, B_true, p, cfg.sigma2);

if ~isfinite(R_true)
    reward = -cfg.rewardClip;
    R_true = 0;
else
    r = (R_true - info.R0) / cfg.rewardScale;
    reward = min(max(r, -cfg.rewardClip), cfg.rewardClip);
end

info.step = info.step + 1;
isDone = info.step >= cfg.maxStepsPerEpisode;

if R_true > info.bestReward
    info.bestReward = R_true;
    info.bestP = p; info.bestY = y;
    info.bestScenarioSeed = info.scenario.seed;
end

% Fresh noisy H for next observation.
H_next_obs = add_csi_noise(H_true, rho_e);

% TRUE gradient — preserved for its directional value.
if isfield(cfg,'useGeometryGradient') && cfg.useGeometryGradient
    gradYnext = compute_geometry_gradient(y, p, info.scenario, cfg);
else
    gradYnext = [];
end

nextObservation = FIM_DDPG_observation(reward, p, y, H_next_obs, ...
    cfg, info.hRef, gradYnext);

info.y = y; info.p = p;
info.H = H_next_obs; info.H_true = H_true; info.B = B_obs;
info.sumRate = R_true; info.sinr = sinr; info.rates = rates;
info.gradY = gradYnext;
end
