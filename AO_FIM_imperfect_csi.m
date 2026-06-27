function result = AO_FIM_imperfect_csi(scenario, y0, Pt, sigma2, zeta, rho_e, cfg, opts)
%AO_FIM_IMPERFECT_CSI  Geometry-only AO under imperfect CSI.
%
% AO operates on H_hat (noisy channel estimate) throughout:
%   - geometry gradient computed using H_hat
%   - line search evaluated using H_hat
%   - water-filling power computed using H_hat
%
% Performance is evaluated using H_true (actual channel).
% This mimics a practical system where only H_hat is available.
%
% Inputs:
%   scenario - FIM scenario struct (contains x_n, z_n, theta, phi, coe_true)
%   y0       - N x 1 initial geometry
%   Pt       - total transmit power
%   sigma2   - noise power
%   zeta     - maximum geometry displacement
%   rho_e    - normalized CSI error variance (0 = perfect CSI)
%   cfg      - system config (for rzfAlpha, wfIter)
%   opts     - AO options (maxAO, verbose, etc.)

if nargin < 8 || isempty(opts), opts = struct(); end
if ~isfield(opts,'maxAO'),   opts.maxAO   = 30;    end
if ~isfield(opts,'wfIter'),  opts.wfIter  = 20;    end
if ~isfield(opts,'verbose'), opts.verbose = false;  end

N = cfg.N; K = cfg.K;
alpha = K * sigma2 / max(Pt, eps);
fdStep = max(1e-6, 1e-3 * max(zeta, 1e-3));

y = min(max(y0(:), 0), zeta);

% True channel at initial geometry.
H_true = Y2channel(scenario.x_n, y, scenario.z_n, ...
    scenario.theta, scenario.phi, scenario.coe_true);
B_true = RZF_directions(H_true, alpha);

% Noisy channel estimate (same geometry, different noise realization per step).
H_hat = add_csi_noise(H_true, rho_e);
B_hat = RZF_directions(H_hat, alpha);

% Initial power from noisy estimate.
p = waterfilling_power(H_hat, B_hat, Pt, sigma2, opts.wfIter);

% Evaluate TRUE performance.
[R_true, ~, ~] = sum_rate(H_true, B_true, p, sigma2);

bestR  = R_true;
bestY  = y;
bestP  = p;

for it = 1:opts.maxAO
    % Fresh noise realization at current geometry (models per-iteration
    % channel re-estimation, e.g. pilot-based feedback).
    H_hat = add_csi_noise(H_true, rho_e);
    B_hat = RZF_directions(H_hat, alpha);

    % Water-filling on noisy estimate.
    p_hat = waterfilling_power(H_hat, B_hat, Pt, sigma2, opts.wfIter);

    % Geometry gradient using noisy channel and noisy power.
    gradY = geom_grad_fd_noisy(y, p_hat, scenario, rho_e, alpha, ...
        sigma2, zeta, fdStep, cfg);

    % Armijo line search on NOISY objective.
    baseRate_hat = sum_rate(H_hat, B_hat, p_hat, sigma2);
    pg = min(max(y + gradY, 0), zeta) - y;
    accepted = false;

    if norm(pg) > 0
        step = 1;
        while step >= 1e-10
            yTrial = min(max(y + step * gradY, 0), zeta);
            d = yTrial - y;
            if norm(d) < 1e-12, step = step*0.5; continue; end

            H_trial = Y2channel(scenario.x_n, yTrial, scenario.z_n, ...
                scenario.theta, scenario.phi, scenario.coe_true);
            H_trial_hat = add_csi_noise(H_trial, rho_e);
            B_trial_hat = RZF_directions(H_trial_hat, alpha);
            p_trial = waterfilling_power(H_trial_hat, B_trial_hat, Pt, sigma2, opts.wfIter);
            rTrial_hat = sum_rate(H_trial_hat, B_trial_hat, p_trial, sigma2);

            if rTrial_hat >= baseRate_hat + 1e-4 * real(gradY.' * d)
                y = yTrial;
                accepted = true;
                break;
            end
            step = step * 0.5;
        end
    end

    % TRUE channel and performance at new geometry.
    H_true = Y2channel(scenario.x_n, y, scenario.z_n, ...
        scenario.theta, scenario.phi, scenario.coe_true);
    B_true = RZF_directions(H_true, alpha);

    % Final power from noisy estimate.
    H_hat = add_csi_noise(H_true, rho_e);
    B_hat = RZF_directions(H_hat, alpha);
    p = waterfilling_power(H_hat, B_hat, Pt, sigma2, opts.wfIter);

    R_true = sum_rate(H_true, B_true, p, sigma2);

    if R_true > bestR
        bestR = R_true; bestY = y; bestP = p;
    end

    if ~accepted, break; end
end

result.y       = bestY;
result.p       = bestP;
result.sumRate = bestR;
result.iterations = it;
end

function gradY = geom_grad_fd_noisy(y, p, scenario, rho_e, alpha, sigma2, zeta, h, cfg)
% FD gradient using noisy channel estimates at each evaluation point.
N = cfg.N;
gradY = zeros(N, 1);

H0 = Y2channel(scenario.x_n, y, scenario.z_n, ...
    scenario.theta, scenario.phi, scenario.coe_true);
H0_hat = add_csi_noise(H0, rho_e);
B0_hat = RZF_directions(H0_hat, alpha);
f0 = sum_rate(H0_hat, B0_hat, p, sigma2);

for n = 1:N
    hp = min(h, zeta - y(n));
    hm = min(h, y(n));
    if hp > 0 && hm > 0
        yp = y; yp(n) = yp(n) + hp;
        ym = y; ym(n) = ym(n) - hm;
        Hp = Y2channel(scenario.x_n, yp, scenario.z_n, ...
            scenario.theta, scenario.phi, scenario.coe_true);
        Hm = Y2channel(scenario.x_n, ym, scenario.z_n, ...
            scenario.theta, scenario.phi, scenario.coe_true);
        Hp_hat = add_csi_noise(Hp, rho_e);
        Hm_hat = add_csi_noise(Hm, rho_e);
        Bp_hat = RZF_directions(Hp_hat, alpha);
        Bm_hat = RZF_directions(Hm_hat, alpha);
        gradY(n) = (sum_rate(Hp_hat,Bp_hat,p,sigma2) - ...
                    sum_rate(Hm_hat,Bm_hat,p,sigma2)) / (hp+hm);
    elseif hp > 0
        yp = y; yp(n) = yp(n) + hp;
        Hp = Y2channel(scenario.x_n, yp, scenario.z_n, ...
            scenario.theta, scenario.phi, scenario.coe_true);
        Hp_hat = add_csi_noise(Hp, rho_e);
        Bp_hat = RZF_directions(Hp_hat, alpha);
        gradY(n) = (sum_rate(Hp_hat,Bp_hat,p,sigma2) - f0) / hp;
    elseif hm > 0
        ym = y; ym(n) = ym(n) - hm;
        Hm = Y2channel(scenario.x_n, ym, scenario.z_n, ...
            scenario.theta, scenario.phi, scenario.coe_true);
        Hm_hat = add_csi_noise(Hm, rho_e);
        Bm_hat = RZF_directions(Hm_hat, alpha);
        gradY(n) = (f0 - sum_rate(Hm_hat,Bm_hat,p,sigma2)) / hm;
    end
end
end
