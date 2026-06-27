function result = greedy_CD_geometry(scenario, Q, Pt, sigma2, zeta, cfg, opts)
%GREEDY_CD_GEOMETRY  Greedy coordinate descent for quantized geometry.
%
% For each element in turn, tries all Q discrete levels and picks the best.
% Repeats for maxSweep full passes until no improvement.
% This is the fair benchmark for quantized DRL — it directly optimizes
% over the discrete feasible set without any continuous relaxation.
%
% Complexity: maxSweep * N * Q channel evaluations.
% For Q=4, N=16, maxSweep=5: 320 evaluations (similar to AO(30) = 1020).

if nargin < 7 || isempty(opts), opts = struct(); end
if ~isfield(opts,'maxSweep'), opts.maxSweep = 10; end
if ~isfield(opts,'wfIter'),   opts.wfIter   = 20; end
if ~isfield(opts,'verbose'),  opts.verbose  = false; end

alpha  = cfg.K * sigma2 / max(Pt, eps);
levels = linspace(0, zeta, Q);

% Initialize at midpoint, quantized.
y = quantize_geometry(0.5*zeta*ones(cfg.N,1), Q, zeta);

[H, B] = chan(y, scenario, alpha);
p      = waterfilling_power(H, B, Pt, sigma2, opts.wfIter);
[R, ~, ~] = sum_rate(H, B, p, sigma2);

bestR = R; bestY = y; bestP = p;

for sw = 1:opts.maxSweep
    improved = false;

    for n = 1:cfg.N
        bestRn = R; bestLn = y(n);

        for q = 1:Q
            if levels(q) == y(n), continue; end
            yTrial    = y; yTrial(n) = levels(q);
            [Ht, Bt] = chan(yTrial, scenario, alpha);
            pt        = waterfilling_power(Ht, Bt, Pt, sigma2, opts.wfIter);
            Rt        = sum_rate(Ht, Bt, pt, sigma2);

            if Rt > bestRn
                bestRn = Rt; bestLn = levels(q);
            end
        end

        if bestLn ~= y(n)
            y(n) = bestLn; R = bestRn; improved = true;
            [H, B] = chan(y, scenario, alpha);
            p = waterfilling_power(H, B, Pt, sigma2, opts.wfIter);
            [R, ~, ~] = sum_rate(H, B, p, sigma2);
        end
    end

    if R > bestR
        bestR = R; bestY = y; bestP = p;
    end

    if opts.verbose
        fprintf('Sweep %d: R=%.4f\n', sw, R);
    end

    if ~improved, break; end
end

result.y        = bestY;
result.p        = bestP;
result.sumRate  = bestR;
result.Q        = Q;
result.sweeps   = sw;
[H, B]          = chan(bestY, scenario, alpha);
[~, result.sinr, result.rates] = sum_rate(H, B, bestP, sigma2);
end

function [H, B] = chan(y, scenario, alpha)
H = Y2channel(scenario.x_n, y, scenario.z_n, ...
    scenario.theta, scenario.phi, scenario.coe_true);
B = RZF_directions(H, alpha);
end
