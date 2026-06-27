function result = AO_FIM_sumrate(x_n,z_n,theta,phi,coe_true,Pt,sigma2,zeta,opts)
%AO_FIM_SUMRATE Alternating optimization for pure sum-rate maximization.
%
% Solves the Case-1 formulation
%
%   maximize_{p,y} sum_k log2(1+SINR_k)
%   subject to p >= 0, sum(p) = Pt, 0 <= y_n <= zeta.
%
% The algorithm alternates between:
%   1) projected-gradient ascent for p on the power simplex;
%   2) projected finite-difference gradient ascent for y on the box.
%
% Zero user powers are allowed. Hence, user starvation is a legitimate
% outcome of this pure sum-rate formulation.
%
% Coordinates and y are normalized by wavelength, consistently with
% Y2channel.m.

if nargin < 9 || isempty(opts)
    opts = struct();
end

% Backward-compatible option aliases.
if isfield(opts,'maxIter') && ~isfield(opts,'maxAO'), opts.maxAO = opts.maxIter; end
if isfield(opts,'tol') && ~isfield(opts,'tolAO'), opts.tolAO = opts.tol; end
if isfield(opts,'gradTol') && ~isfield(opts,'geometryPGTol'), opts.geometryPGTol = opts.gradTol; end
if isfield(opts,'geometryStep') && ~isfield(opts,'initialGeometryStep'), opts.initialGeometryStep = opts.geometryStep; end
if isfield(opts,'minStep') && ~isfield(opts,'minLineSearchStep'), opts.minLineSearchStep = opts.minStep; end

D = struct( ...
    'y0', [], ...
    'p0', [], ...
    'maxAO', 300, ...
    'maxPowerIter', 500, ...
    'tolAO', 1e-7, ...
    'powerPGTol', 1e-8, ...
    'geometryPGTol', 1e-5, ...
    'rzfAlpha', [], ...
    'fdStep', [], ...
    'initialPowerStep', 1, ...
    'initialGeometryStep', 1, ...
    'armijo', 1e-4, ...
    'backtrack', 0.5, ...
    'minLineSearchStep', 1e-10, ...
    'geometryTol', 1e-12, ...
    'verbose', true);
fn = fieldnames(D);
for i = 1:numel(fn)
    if ~isfield(opts,fn{i}) || isempty(opts.(fn{i}))
        opts.(fn{i}) = D.(fn{i});
    end
end

validateattributes(x_n,{'double'},{'column','real','finite'});
validateattributes(z_n,{'double'},{'column','real','finite'});
validateattributes(theta,{'double'},{'column','real','finite'});
validateattributes(phi,{'double'},{'column','real','finite'});
validateattributes(coe_true,{'double'},{'2d','finite'});
validateattributes(Pt,{'double'},{'scalar','real','finite','nonnegative'});
validateattributes(sigma2,{'double'},{'scalar','real','finite','positive'});
validateattributes(zeta,{'double'},{'scalar','real','finite','nonnegative'});
validateattributes(opts.maxAO,{'double'},{'scalar','integer','positive'});
validateattributes(opts.maxPowerIter,{'double'},{'scalar','integer','positive'});
validateattributes(opts.backtrack,{'double'},{'scalar','real','>',0,'<',1});

N = numel(x_n);
K = size(coe_true,2);
assert(numel(z_n)==N,'x_n and z_n must have equal length.');
assert(size(coe_true,1)==numel(theta),'coe_true must have size L-by-K.');
assert(numel(phi)==numel(theta),'theta and phi must have equal length.');

if isempty(opts.y0)
    y = 0.5*zeta*ones(N,1);
else
    assert(numel(opts.y0)==N,'opts.y0 must contain N entries.');
    y = project_box(opts.y0(:),zeta);
end

if isempty(opts.p0)
    p = (Pt/K)*ones(K,1);
else
    assert(numel(opts.p0)==K,'opts.p0 must contain K entries.');
    p = project_simplex(opts.p0(:),Pt);
end

if isempty(opts.rzfAlpha)
    alpha = K*sigma2/max(Pt,eps);
else
    alpha = opts.rzfAlpha;
end

if isempty(opts.fdStep)
    fdStep = max(1e-6,1e-3*max(zeta,1e-3));
else
    fdStep = opts.fdStep;
end

history.sumRate = nan(opts.maxAO+1,1);
history.objectiveIncrease = nan(opts.maxAO,1);
history.relativeChange = nan(opts.maxAO,1);
history.geometryPGNorm = nan(opts.maxAO,1);
history.powerPGNorm = nan(opts.maxAO,1);
history.geometryStep = nan(opts.maxAO,1);
history.powerIterations = nan(opts.maxAO,1);
history.lineSearchAccepted = false(opts.maxAO,1);
history.y = nan(N,opts.maxAO+1);
history.p = nan(K,opts.maxAO+1);

[H,B] = dynamic_model(y,x_n,z_n,theta,phi,coe_true,alpha);
[p,pInfo] = optimize_power_sumrate(H,B,Pt,sigma2,p,opts);
[sumRate,sinr,rates] = sum_rate(H,B,p,sigma2);

history.sumRate(1) = sumRate;
history.y(:,1) = y;
history.p(:,1) = p;

converged = false;
stopReason = 'Maximum AO iteration count reached.';
lastIteration = 0;

if opts.verbose
    fprintf('Initial: Rsum = %.8f bit/s/Hz, power = %.6e W\n',sumRate,sum(p));
end

for it = 1:opts.maxAO
    lastIteration = it;
    oldRate = sumRate;

    % ---- Block 1: optimize p for fixed geometry ----
    [p,pInfo] = optimize_power_sumrate(H,B,Pt,sigma2,p,opts);
    [baseRate,~,~] = sum_rate(H,B,p,sigma2);

    % ---- Block 2: optimize geometry for fixed p ----
    gradY = geometry_gradient_fd(y,p,x_n,z_n,theta,phi,coe_true, ...
        sigma2,alpha,zeta,fdStep);
    geometryPG = project_box(y + gradY,zeta) - y;
    geometryPGNorm = norm(geometryPG);

    accepted = false;
    acceptedStep = 0;

    if geometryPGNorm > 0
        % Use the actual gradient; do not normalize it.
        direction = gradY;
        step = opts.initialGeometryStep;

        while step >= opts.minLineSearchStep
            yTrial = project_box(y + step*direction,zeta);
            displacement = yTrial-y;

            if norm(displacement) <= opts.geometryTol
                step = step*opts.backtrack;
                continue;
            end

            [HTrial,BTrial] = dynamic_model(yTrial,x_n,z_n,theta,phi,coe_true,alpha);
            trialRate = sum_rate(HTrial,BTrial,p,sigma2);
            armijoGain = opts.armijo*real(gradY.'*displacement);

            if trialRate >= baseRate + armijoGain
                y = yTrial;
                H = HTrial;
                B = BTrial;
                accepted = true;
                acceptedStep = step;
                break;
            end
            step = step*opts.backtrack;
        end
    end

    % Re-optimize p after the geometry update.
    [p,pInfo] = optimize_power_sumrate(H,B,Pt,sigma2,p,opts);
    [sumRate,sinr,rates] = sum_rate(H,B,p,sigma2);

    objectiveIncrease = sumRate-oldRate;
    relativeChange = abs(objectiveIncrease)/max(abs(oldRate),1e-12);

    gradYnew = geometry_gradient_fd(y,p,x_n,z_n,theta,phi,coe_true, ...
        sigma2,alpha,zeta,fdStep);
    geometryPGnew = project_box(y + gradYnew,zeta)-y;
    geometryPGNormNew = norm(geometryPGnew);

    [~,powerPGNormNew] = power_gradient_mapping(H,B,p,Pt,sigma2);

    history.sumRate(it+1) = sumRate;
    history.objectiveIncrease(it) = objectiveIncrease;
    history.relativeChange(it) = relativeChange;
    history.geometryPGNorm(it) = geometryPGNormNew;
    history.powerPGNorm(it) = powerPGNormNew;
    history.geometryStep(it) = acceptedStep;
    history.powerIterations(it) = pInfo.iterations;
    history.lineSearchAccepted(it) = accepted;
    history.y(:,it+1) = y;
    history.p(:,it+1) = p;

    if opts.verbose
        fprintf(['AO %3d: Rsum = %.8f, increase = %+.3e, rel = %.3e, ', ...
            '||PG_y|| = %.3e, ||PG_p|| = %.3e, step_y = %.3e, P-it = %d\n'], ...
            it,sumRate,objectiveIncrease,relativeChange,geometryPGNormNew, ...
            powerPGNormNew,acceptedStep,pInfo.iterations);
    end

    if relativeChange <= opts.tolAO && ...
            geometryPGNormNew <= opts.geometryPGTol && ...
            powerPGNormNew <= opts.powerPGTol
        converged = true;
        stopReason = ['Relative objective change and both projected-gradient ', ...
                      'norms satisfy their tolerances.'];
        break;
    end

    if ~accepted && geometryPGNormNew > opts.geometryPGTol
        stopReason = ['Geometry line search failed before geometry ', ...
                      'stationarity was reached.'];
        break;
    end
end

last = lastIteration+1;
history.sumRate = history.sumRate(1:last);
history.objectiveIncrease = history.objectiveIncrease(1:lastIteration);
history.relativeChange = history.relativeChange(1:lastIteration);
history.geometryPGNorm = history.geometryPGNorm(1:lastIteration);
history.powerPGNorm = history.powerPGNorm(1:lastIteration);
history.geometryStep = history.geometryStep(1:lastIteration);
history.powerIterations = history.powerIterations(1:lastIteration);
history.lineSearchAccepted = history.lineSearchAccepted(1:lastIteration);
history.y = history.y(:,1:last);
history.p = history.p(:,1:last);

result.y = y;
result.p = p;
result.H = H;
result.B = B;
result.sinr = sinr;
result.rates = rates;
result.sumRate = sumRate;
result.rzfAlpha = alpha;
result.converged = converged;
result.stopReason = stopReason;
result.iterations = lastIteration;
result.history = history;
end

function [H,B] = dynamic_model(y,x_n,z_n,theta,phi,coe_true,alpha)
H = Y2channel(x_n,y,z_n,theta,phi,coe_true);
B = RZF_directions(H,alpha);
end

function [p,info] = optimize_power_sumrate(H,B,Pt,sigma2,p0,opts)
% Projected-gradient ascent on {p>=0, sum(p)=Pt}.
p = project_simplex(p0,Pt);
info.iterations = 0;
info.converged = false;

for q = 1:opts.maxPowerIter
    info.iterations = q;
    [f,~,~] = sum_rate(H,B,p,sigma2);
    grad = power_gradient(H,B,p,sigma2);
    mapping = project_simplex(p + grad,Pt)-p;
    pgNorm = norm(mapping);

    if pgNorm <= opts.powerPGTol
        info.converged = true;
        break;
    end

    step = opts.initialPowerStep;
    accepted = false;
    while step >= opts.minLineSearchStep
        pTrial = project_simplex(p + step*grad,Pt);
        d = pTrial-p;
        if norm(d) <= eps(max(1,norm(p)))
            step = step*opts.backtrack;
            continue;
        end
        fTrial = sum_rate(H,B,pTrial,sigma2);
        if fTrial >= f + opts.armijo*real(grad.'*d)
            p = pTrial;
            accepted = true;
            break;
        end
        step = step*opts.backtrack;
    end

    if ~accepted
        break;
    end
end

[~,info.projectedGradientNorm] = power_gradient_mapping(H,B,p,Pt,sigma2);
end

function grad = power_gradient(H,B,p,sigma2)
% Exact gradient of sum_k log2(1+SINR_k) for fixed H and B.
G = abs(H'*B).^2;                 % G(k,j)=|h_k^H b_j|^2
T = sigma2 + G*p;                 % signal + interference + noise
I = T - diag(G).*p;               % interference + noise
T = max(T,realmin);
I = max(I,realmin);
K = numel(p);
grad = zeros(K,1);
for m = 1:K
    grad(m) = sum(G(:,m)./T) - sum(G([1:m-1,m+1:K],m)./I([1:m-1,m+1:K]));
end
grad = grad/log(2);
end

function [mapping,nrm] = power_gradient_mapping(H,B,p,Pt,sigma2)
grad = power_gradient(H,B,p,sigma2);
mapping = project_simplex(p + grad,Pt)-p;
nrm = norm(mapping);
end

function grad = geometry_gradient_fd(y,p,x_n,z_n,theta,phi,coe_true, ...
    sigma2,alpha,zeta,h)
% Bound-aware finite-difference gradient of the complete dynamic-RZF rate.
N = numel(y);
grad = zeros(N,1);
[H0,B0] = dynamic_model(y,x_n,z_n,theta,phi,coe_true,alpha);
f0 = sum_rate(H0,B0,p,sigma2);

for n = 1:N
    hp = min(h,zeta-y(n));
    hm = min(h,y(n));
    if hp > 0 && hm > 0
        yp = y; ym = y;
        yp(n) = yp(n)+hp;
        ym(n) = ym(n)-hm;
        [Hp,Bp] = dynamic_model(yp,x_n,z_n,theta,phi,coe_true,alpha);
        [Hm,Bm] = dynamic_model(ym,x_n,z_n,theta,phi,coe_true,alpha);
        fp = sum_rate(Hp,Bp,p,sigma2);
        fm = sum_rate(Hm,Bm,p,sigma2);
        grad(n) = (fp-fm)/(hp+hm);
    elseif hp > 0
        yp = y; yp(n)=yp(n)+hp;
        [Hp,Bp] = dynamic_model(yp,x_n,z_n,theta,phi,coe_true,alpha);
        grad(n) = (sum_rate(Hp,Bp,p,sigma2)-f0)/hp;
    elseif hm > 0
        ym = y; ym(n)=ym(n)-hm;
        [Hm,Bm] = dynamic_model(ym,x_n,z_n,theta,phi,coe_true,alpha);
        grad(n) = (f0-sum_rate(Hm,Bm,p,sigma2))/hm;
    end
end
end

function y = project_box(y,zeta)
y = min(max(y,0),zeta);
end

function x = project_simplex(v,s)
% Euclidean projection onto {x>=0, sum(x)=s}.
v = v(:);
if s == 0
    x = zeros(size(v));
    return;
end
u = sort(v,'descend');
cssv = cumsum(u)-s;
rho = find(u-cssv./(1:numel(u))' > 0,1,'last');
if isempty(rho)
    x = (s/numel(v))*ones(size(v));
    return;
end
theta = cssv(rho)/rho;
x = max(v-theta,0);
% Remove tiny accumulated roundoff while preserving nonnegativity.
if sum(x) > 0
    x = x*(s/sum(x));
end
end
