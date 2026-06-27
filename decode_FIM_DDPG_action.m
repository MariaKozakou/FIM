function [p, y, aNormalized] = decode_FIM_DDPG_action(action, yPrev, cfg, gradY, H, B)
%DECODE_FIM_DDPG_ACTION  Map actor output to feasible (p, y).
%
% When cfg.powerMode == 'waterfilling':
%   The action contains ONLY geometry controls (N values).
%   Power is computed by water-filling on the NEW geometry's channel.
%   Requires H, B (channel & RZF at new geometry) — caller passes them,
%   or this function computes them if a scenario is available via gradY path.
%
% When cfg.powerMode == 'learned':
%   The action contains K power logits + geometry controls (legacy).
%
% For geometry, modes: 'gradient_prop' (default), 'gradient_mask',
% 'gradient_step', 'incremental'.

if nargin < 4, gradY = []; end
if nargin < 5, H = []; end
if nargin < 6, B = []; end

u = double(action(:));
u(~isfinite(u)) = 0;
u = min(max(u, -10), 10);

waterfilling = isfield(cfg,'powerMode') && strcmp(cfg.powerMode,'waterfilling');

if waterfilling
    % Action is geometry-only: first N entries are geometry controls.
    geomRaw = u(1:cfg.N);
    powerLogits = [];
else
    % Action is [K power logits; geometry controls].
    powerLogits = u(1:cfg.K);
    geomRaw     = u(cfg.K+1:end);
end

% ---- Geometry update ----
switch cfg.geometryActionMode
    case 'gradient_prop'
        m = sigmoid_vec(geomRaw(1:cfg.N));
        if ~isempty(gradY)
            gNorm = norm(gradY(:));
            if gNorm > eps
                gHat = gradY(:) / gNorm * sqrt(cfg.N);
            else
                gHat = zeros(cfg.N, 1);
            end
        else
            gHat = zeros(cfg.N, 1);
        end
        y = min(max(yPrev(:) + m .* gHat * cfg.maxGeometryStep, 0), cfg.zeta);

    case 'gradient_mask'
        m = sigmoid_vec(geomRaw(1:cfg.N));
        if ~isempty(gradY) && any(gradY ~= 0)
            direction = sign(gradY(:));
        else
            direction = zeros(cfg.N, 1);
        end
        y = min(max(yPrev(:) + m .* cfg.maxGeometryStep .* direction, 0), cfg.zeta);

    case 'gradient_step'
        alpha = sigmoid_scalar(geomRaw(1));
        if ~isempty(gradY) && norm(gradY) > eps
            gHat = gradY(:) / max(abs(gradY(:)));
        else
            gHat = zeros(cfg.N, 1);
        end
        y = min(max(yPrev(:) + alpha * cfg.maxGeometryStep * gHat, 0), cfg.zeta);

    otherwise  % 'incremental'
        maxStep = cfg.maxGeometryStepFraction * cfg.zeta;
        y = min(max(yPrev(:) + maxStep * geomRaw(1:cfg.N), 0), cfg.zeta);
end

% ---- Power allocation ----
if waterfilling
    % Power set by water-filling on the new geometry. The caller is
    % responsible for recomputing H,B at y and water-filling; but if H,B
    % were passed for the CURRENT y they are stale. To keep decode self-
    % contained we return p = [] sentinel and let the step function fill it.
    if ~isempty(H) && ~isempty(B)
        p = waterfilling_power(H, B, cfg.Pt, cfg.sigma2, cfg.wfIter);
    else
        p = [];   % step function will compute after building H(y)
    end
else
    logits = powerLogits / cfg.powerSoftmaxTemperature;
    logits = logits - max(logits);
    w = exp(logits);
    p = cfg.Pt * w / max(sum(w), eps);
end

if isempty(p)
    aNormalized = y / cfg.zeta;
else
    % Apply quantization if enabled.
if isfield(cfg,'quantizeGeometry') && cfg.quantizeGeometry
    y = quantize_geometry(y, cfg.Q, cfg.zeta);
end

aNormalized = [p / cfg.Pt; y / cfg.zeta];
end
end

function s = sigmoid_vec(x)
s = zeros(size(x));
pos = x >= 0;
s(pos)  = 1 ./ (1 + exp(-x(pos)));
e       = exp(x(~pos));
s(~pos) = e ./ (1 + e);
end

function s = sigmoid_scalar(x)
if x >= 0, s = 1/(1+exp(-x)); else, e=exp(x); s=e/(1+e); end
end
