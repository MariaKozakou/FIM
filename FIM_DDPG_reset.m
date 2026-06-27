function [initialObservation, info] = FIM_DDPG_reset(cfg)
%FIM_DDPG_RESET  Episode init: noisy H in observation, true gradient.

persistent resetCounter
if isempty(resetCounter), resetCounter = 0; end
resetCounter = resetCounter + 1;

episodeStride = cfg.maxStepsPerEpisode + 1;
seed = cfg.baseSeed + (resetCounter - 1) * episodeStride;
scenario = generate_FIM_scenario(cfg, seed);

y0    = 0.5 * cfg.zeta * ones(cfg.N, 1);
alpha = cfg.K * cfg.sigma2 / max(cfg.Pt, eps);

% True channel.
H_true = Y2channel(scenario.x_n, y0, scenario.z_n, ...
    scenario.theta, scenario.phi, scenario.coe_true);
B_true = RZF_directions(H_true, alpha);

% Noisy channel estimate.
rho_e = 0;
if isfield(cfg,'rho_e_train'), rho_e = cfg.rho_e_train; end
H_obs = add_csi_noise(H_true, rho_e);
B_obs = RZF_directions(H_obs, alpha);

% Power from noisy estimate.
p0 = waterfilling_power(H_obs, B_obs, cfg.Pt, cfg.sigma2, cfg.wfIter);

% TRUE initial rate (reward baseline).
[R0, sinr0, rates0] = sum_rate(H_true, B_true, p0, cfg.sigma2);

if cfg.useFixedChannelNorm
    hRef = max(norm(H_obs,'fro'), realmin);
else
    hRef = 1;
end

% TRUE gradient — reliable direction for geometry action.
if isfield(cfg,'useGeometryGradient') && cfg.useGeometryGradient
    gradY0 = compute_geometry_gradient(y0, p0, scenario, cfg);
else
    gradY0 = zeros(cfg.N, 1);
end

% Observation: noisy H as channel feature, true gradient.
initialObservation = FIM_DDPG_observation(0, p0, y0, H_obs, cfg, hRef, gradY0);

info.cfg = cfg; info.step = 0; info.episodeSeed = seed;
info.scenario = scenario; info.hRef = hRef; info.rho_e = rho_e;
info.p = p0; info.y = y0;
info.H = H_obs; info.H_true = H_true; info.B = B_obs;
info.sumRate = R0; info.sinr = sinr0; info.rates = rates0;
info.R0 = R0; info.bestReward = R0;
info.bestP = p0; info.bestY = y0; info.bestScenarioSeed = seed;
info.gradY = gradY0;
end
