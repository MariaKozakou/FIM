function p = waterfilling_power(H, B, Pt, sigma2, maxIter)
%WATERFILLING_POWER  Iterative water-filling power allocation for MU-MISO RZF.
%
% Given fixed geometry-dependent channel H (N x K) and RZF directions
% B (N x K), allocates transmit powers p (K x 1) to approximately maximize
% sum-rate under the total-power constraint sum(p) = Pt.
%
% This is the classical iterative water-filling used by SIM/FIM DRL papers:
% treat each user's interference as fixed, then water-fill across users.
% Iterate until the allocation converges.
%
%   p_k = max(mu - 1/g_k, 0),   sum_k p_k = Pt
%
% where g_k is the effective channel gain of user k including interference
% from the current allocation, and mu is the water level.
%
% Inputs:
%   H       - N x K geometry-dependent channel (columns = users)
%   B       - N x K column-normalized RZF directions
%   Pt      - total transmit power budget
%   sigma2  - noise power
%   maxIter - max water-filling iterations (default 20)
%
% Output:
%   p       - K x 1 power allocation, p >= 0, sum(p) = Pt

if nargin < 5 || isempty(maxIter), maxIter = 20; end

K = size(H, 2);
G = abs(H' * B).^2;          % G(k,j) = |h_k^H b_j|^2
desiredGain = diag(G);        % |h_k^H b_k|^2

% Initialize with equal power.
p = (Pt / K) * ones(K, 1);

for iter = 1:maxIter
    pPrev = p;

    % Effective per-user gain including current interference:
    %   g_k = |h_k^H b_k|^2 / (sigma2 + sum_{j~=k} p_j |h_k^H b_j|^2)
    interf = G * p - desiredGain .* p;     % interference at each user
    noisePlusInterf = sigma2 + interf;     % K x 1
    g = desiredGain ./ max(noisePlusInterf, realmin);

    % Water-fill: p_k = max(mu - 1/g_k, 0), sum p_k = Pt.
    invg = 1 ./ max(g, realmin);
    p = waterfill_level(invg, Pt);

    if norm(p - pPrev) < 1e-10 * max(Pt, 1)
        break;
    end
end
end

function p = waterfill_level(invg, Pt)
%WATERFILL_LEVEL  Solve max sum log(1 + g_k p_k) s.t. sum p = Pt, p>=0.
% Classic water-filling: p_k = max(mu - invg_k, 0), choose mu so sum = Pt.
invg = invg(:);
K = numel(invg);

% Sort thresholds ascending.
[s, ord] = sort(invg, 'ascend');

% Try including users 1..m (those with smallest invg) and solve for mu.
% mu = (Pt + sum_{i<=m} s_i) / m, valid if mu > s_m.
cs = cumsum(s);
pSorted = zeros(K, 1);
for m = K:-1:1
    mu = (Pt + cs(m)) / m;
    if mu > s(m)
        pSorted(1:m) = mu - s(1:m);
        pSorted(m+1:end) = 0;
        break;
    end
end

% Unsort back to original user order.
p = zeros(K, 1);
p(ord) = pSorted;

% Numerical cleanup: enforce sum = Pt exactly.
p = max(p, 0);
if sum(p) > 0
    p = p * (Pt / sum(p));
end
end
