function obs = FIM_DDPG_observation(previousReward, previousP, previousY, H, cfg, hRef, gradY)
%FIM_DDPG_OBSERVATION  Build state vector (v8: optional gradient feature).
%
% obs = [prev_reward(1); prev_p/Pt(K); prev_y/zeta(N);
%        Re(H)/hRef(NK); Im(H)/hRef(NK); gradY_norm(N)]   if useGeometryGradient
% obs = [prev_reward(1); prev_p/Pt(K); prev_y/zeta(N);
%        Re(H)/hRef(NK); Im(H)/hRef(NK)]                   otherwise

if nargin < 6 || isempty(hRef)
    hRef = max(abs(H(:)));
    if ~isfinite(hRef) || hRef < realmin, hRef = 1; end
end

Hn     = H / hRef;
HnReal = min(max(real(Hn), -cfg.channelClip), cfg.channelClip);
HnImag = min(max(imag(Hn), -cfg.channelClip), cfg.channelClip);

rewardFeature = double(previousReward);
pFeature      = double(previousP(:) / cfg.Pt);
yFeature      = double(previousY(:) / cfg.zeta);

obs = [rewardFeature; pFeature; yFeature; HnReal(:); HnImag(:)];

% Append normalized gradient if requested.
if isfield(cfg,'useGeometryGradient') && cfg.useGeometryGradient
    if nargin >= 7 && ~isempty(gradY)
        gn = double(gradY(:)) / cfg.gradClip;
        gn = min(max(gn, -1), 1);
    else
        gn = zeros(cfg.N, 1);
    end
    obs = [obs; gn];
end

obs = double(obs(:));
obs(~isfinite(obs)) = 0;
end
