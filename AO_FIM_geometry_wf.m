function result = AO_FIM_geometry_wf(x_n, z_n, theta, phi, coe_true, Pt, sigma2, zeta, opts)
%AO_FIM_GEOMETRY_WF  Geometry-only AO with water-filling power allocation.
%
% This is the fair AO benchmark for geometry-only DRL: it optimizes ONLY
% the FIM geometry y via projected gradient ascent + Armijo line search,
% and sets the power by iterative water-filling after each geometry update
% (instead of projected-gradient ascent on the simplex).
%
% Both this AO and the geometry-only DRL therefore use the SAME power rule
% (water-filling), so the comparison isolates the geometry optimization.
%
% Loop:
%   1) p <- waterfilling(H(y), B(y))
%   2) gradient ascent step on y (Armijo line search), keep p fixed
%   3) repeat
%
% Coordinates and y are normalized by wavelength (consistent with Y2channel).

if nargin < 9 || isempty(opts), opts = struct(); end

D = struct( ...
    'y0', [], ...
    'maxAO', 300, ...
    'wfIter', 20, ...
    'tolAO', 1e-7, ...
    'geometryPGTol', 1e-5, ...
    'rzfAlpha', [], ...
    'fdStep', [], ...
    'initialGeometryStep', 1, ...
    'armijo', 1e-4, ...
    'backtrack', 0.5, ...
    'minLineSearchStep', 1e-10, ...
    'geometryTol', 1e-12, ...
    'verbose', false);
fn = fieldnames(D);
for i = 1:numel(fn)
    if ~isfield(opts,fn{i}) || isempty(opts.(fn{i}))
        opts.(fn{i}) = D.(fn{i});
    end
end

N = numel(x_n);
K = size(coe_true, 2);

if isempty(opts.y0)
    y = 0.5 * zeta * ones(N, 1);
else
    y = min(max(opts.y0(:), 0), zeta);
end

if isempty(opts.rzfAlpha)
    alpha = K * sigma2 / max(Pt, eps);
else
    alpha = opts.rzfAlpha;
end

if isempty(opts.fdStep)
    fdStep = max(1e-6, 1e-3 * max(zeta, 1e-3));
else
    fdStep = opts.fdStep;
end

[H, B] = dyn_model(y, x_n, z_n, theta, phi, coe_true, alpha);
p = waterfilling_power(H, B, Pt, sigma2, opts.wfIter);
[sumRate, sinr, rates] = sum_rate(H, B, p, sigma2);

history.sumRate = nan(opts.maxAO+1, 1);
history.sumRate(1) = sumRate;

converged = false;
lastIter = 0;

if opts.verbose
    fprintf('Init: Rsum = %.6f\n', sumRate);
end

for it = 1:opts.maxAO
    lastIter = it;
    oldRate = sumRate;

    % Power via water-filling for current geometry.
    p = waterfilling_power(H, B, Pt, sigma2, opts.wfIter);
    baseRate = sum_rate(H, B, p, sigma2);

    % Geometry gradient (finite differences), p fixed.
    gradY = geom_grad_fd(y, p, x_n, z_n, theta, phi, coe_true, ...
        sigma2, alpha, zeta, fdStep);
    pg = min(max(y + gradY, 0), zeta) - y;
    pgNorm = norm(pg);

    accepted = false; acceptedStep = 0;
    if pgNorm > 0
        step = opts.initialGeometryStep;
        while step >= opts.minLineSearchStep
            yTrial = min(max(y + step*gradY, 0), zeta);
            d = yTrial - y;
            if norm(d) <= opts.geometryTol
                step = step*opts.backtrack; continue;
            end
            [HT, BT] = dyn_model(yTrial, x_n, z_n, theta, phi, coe_true, alpha);
            pT = waterfilling_power(HT, BT, Pt, sigma2, opts.wfIter);
            rT = sum_rate(HT, BT, pT, sigma2);
            if rT >= baseRate + opts.armijo*real(gradY.'*d)
                y = yTrial; H = HT; B = BT;
                accepted = true; acceptedStep = step; break;
            end
            step = step*opts.backtrack;
        end
    end

    % Final water-fill after geometry update.
    p = waterfilling_power(H, B, Pt, sigma2, opts.wfIter);
    [sumRate, sinr, rates] = sum_rate(H, B, p, sigma2);
    history.sumRate(it+1) = sumRate;

    relChange = abs(sumRate - oldRate) / max(abs(oldRate), 1e-12);

    if opts.verbose
        fprintf('AO %3d: Rsum = %.6f (step %.2e)\n', it, sumRate, acceptedStep);
    end

    if relChange <= opts.tolAO && pgNorm <= opts.geometryPGTol
        converged = true; break;
    end
    if ~accepted && pgNorm > opts.geometryPGTol
        break;   % line search failed
    end
end

history.sumRate = history.sumRate(1:lastIter+1);

result.y = y; result.p = p; result.H = H; result.B = B;
result.sinr = sinr; result.rates = rates;
result.sumRate = sumRate; result.rzfAlpha = alpha;
result.converged = converged; result.iterations = lastIter;
result.history = history;
end

function [H, B] = dyn_model(y, x_n, z_n, theta, phi, coe_true, alpha)
H = Y2channel(x_n, y, z_n, theta, phi, coe_true);
B = RZF_directions(H, alpha);
end

function grad = geom_grad_fd(y, p, x_n, z_n, theta, phi, coe_true, sigma2, alpha, zeta, h)
N = numel(y); grad = zeros(N, 1);
[H0, B0] = dyn_model(y, x_n, z_n, theta, phi, coe_true, alpha);
f0 = sum_rate(H0, B0, p, sigma2);
for n = 1:N
    hp = min(h, zeta - y(n)); hm = min(h, y(n));
    if hp > 0 && hm > 0
        yp = y; ym = y; yp(n)=yp(n)+hp; ym(n)=ym(n)-hm;
        [Hp,Bp]=dyn_model(yp,x_n,z_n,theta,phi,coe_true,alpha);
        [Hm,Bm]=dyn_model(ym,x_n,z_n,theta,phi,coe_true,alpha);
        grad(n)=(sum_rate(Hp,Bp,p,sigma2)-sum_rate(Hm,Bm,p,sigma2))/(hp+hm);
    elseif hp > 0
        yp=y; yp(n)=yp(n)+hp; [Hp,Bp]=dyn_model(yp,x_n,z_n,theta,phi,coe_true,alpha);
        grad(n)=(sum_rate(Hp,Bp,p,sigma2)-f0)/hp;
    elseif hm > 0
        ym=y; ym(n)=ym(n)-hm; [Hm,Bm]=dyn_model(ym,x_n,z_n,theta,phi,coe_true,alpha);
        grad(n)=(f0-sum_rate(Hm,Bm,p,sigma2))/hm;
    end
end
end
