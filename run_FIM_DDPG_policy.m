function result = run_FIM_DDPG_policy(agent, scenario, cfg, nStepsOverride)
%RUN_FIM_DDPG_POLICY  Deterministic rollout v13 (geometry-only + water-filling).

if nargin < 4 || isempty(nStepsOverride)
    nSteps = 3 * cfg.maxStepsPerEpisode;
else
    nSteps = nStepsOverride;
end

y  = 0.5 * cfg.zeta * ones(cfg.N, 1);
[H, B] = FIM_channel_and_RZF(y, scenario, cfg);

if strcmp(cfg.powerMode, 'waterfilling')
    p = waterfilling_power(H, B, cfg.Pt, cfg.sigma2, cfg.wfIter);
else
    p = (cfg.Pt / cfg.K) * ones(cfg.K, 1);
end
[R0, sinr0, rates0] = sum_rate(H, B, p, cfg.sigma2);

if cfg.useFixedChannelNorm
    hRef = max(norm(H,'fro'), realmin);
else
    hRef = [];
end

if isfield(cfg,'useGeometryGradient') && cfg.useGeometryGradient
    gradY = compute_geometry_gradient(y, p, scenario, cfg);
else
    gradY = [];
end

bestR = R0; bestP = p; bestY = y;
bestSinr = sinr0; bestRates = rates0; bestH = H; bestB = B;
prevReward = 0;

tStart = tic;
for t = 1:nSteps
    obs    = FIM_DDPG_observation(prevReward, p, y, H, cfg, hRef, gradY);
    action = get_DDPG_action_compat(agent, obs);
    [~, y] = decode_FIM_DDPG_action(action, y, cfg, gradY);

    [H, B] = FIM_channel_and_RZF(y, scenario, cfg);
    if strcmp(cfg.powerMode, 'waterfilling')
        p = waterfilling_power(H, B, cfg.Pt, cfg.sigma2, cfg.wfIter);
    end
    [R, sinr, rates] = sum_rate(H, B, p, cfg.sigma2);
    if ~isfinite(R), R = bestR; end

    r = (R - R0) / cfg.rewardScale;
    prevReward = min(max(r, -cfg.rewardClip), cfg.rewardClip);

    if isfield(cfg,'useGeometryGradient') && cfg.useGeometryGradient
        gradY = compute_geometry_gradient(y, p, scenario, cfg);
    end

    if R > bestR
        bestR = R; bestP = p; bestY = y;
        bestSinr = sinr; bestRates = rates; bestH = H; bestB = B;
    end
end
runtime = toc(tStart);

result.initialRate = R0;
result.initialP = []; result.initialY = 0.5*cfg.zeta*ones(cfg.N,1);
result.initialSINR = sinr0; result.initialRates = rates0;
result.sumRate = bestR; result.p = bestP; result.y = bestY;
result.H = bestH; result.B = bestB;
result.sinr = bestSinr; result.rates = bestRates;
result.runtime = runtime; result.nSteps = nSteps;
end
