function result = run_FIM_DDPG_policy_from(agent, scenario, cfg, yStart, nSteps)
%RUN_FIM_DDPG_POLICY_FROM  Rollout from an arbitrary starting geometry.
% Identical to run_FIM_DDPG_policy but starts from yStart instead of zeta/2.
% Used for multi-start evaluation.

if nargin < 5 || isempty(nSteps)
    nSteps = 3 * cfg.maxStepsPerEpisode;
end

y = min(max(yStart(:), 0), cfg.zeta);
[H, B] = FIM_channel_and_RZF(y, scenario, cfg);
p = waterfilling_power(H, B, cfg.Pt, cfg.sigma2, cfg.wfIter);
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
bestSinr = sinr0; bestRates = rates0;
prevReward = 0;

for t = 1:nSteps
    obs    = FIM_DDPG_observation(prevReward, p, y, H, cfg, hRef, gradY);
    action = get_DDPG_action_compat(agent, obs);
    [~, y] = decode_FIM_DDPG_action(action, y, cfg, gradY);

    [H, B] = FIM_channel_and_RZF(y, scenario, cfg);
    p = waterfilling_power(H, B, cfg.Pt, cfg.sigma2, cfg.wfIter);
    [R, sinr, rates] = sum_rate(H, B, p, cfg.sigma2);
    if ~isfinite(R), R = bestR; end

    r = (R - R0) / cfg.rewardScale;
    prevReward = min(max(r, -cfg.rewardClip), cfg.rewardClip);

    if isfield(cfg,'useGeometryGradient') && cfg.useGeometryGradient
        gradY = compute_geometry_gradient(y, p, scenario, cfg);
    end

    if R > bestR
        bestR = R; bestP = p; bestY = y;
        bestSinr = sinr; bestRates = rates;
    end
end

result.sumRate = bestR;
result.p = bestP; result.y = bestY;
result.sinr = bestSinr; result.rates = bestRates;
result.initialRate = R0;
end
