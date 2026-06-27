function gradY = compute_geometry_gradient(y, p, scenario, cfg)
%COMPUTE_GEOMETRY_GRADIENT  FD gradient of sum-rate w.r.t. FIM geometry.
% This is the same gradient used by AO (geometry_gradient_fd in AO_FIM_sumrate).
% Including it in the observation gives the actor a direct learning signal:
% it just needs to learn "move in the gradient direction".

N  = cfg.N;
h  = max(cfg.zeta * 1e-3, 1e-6);   % FD step size (0.1% of zeta)

% Baseline
[H0, B0] = FIM_channel_and_RZF(y, scenario, cfg);
f0 = sum_rate(H0, B0, p, cfg.sigma2);

gradY = zeros(N, 1);
for n = 1:N
    hp = min(h, cfg.zeta - y(n));
    hm = min(h, y(n));
    if hp > 0 && hm > 0
        yp = y; yp(n) = yp(n) + hp;
        ym = y; ym(n) = ym(n) - hm;
        [Hp, Bp] = FIM_channel_and_RZF(yp, scenario, cfg);
        [Hm, Bm] = FIM_channel_and_RZF(ym, scenario, cfg);
        gradY(n) = (sum_rate(Hp,Bp,p,cfg.sigma2) - sum_rate(Hm,Bm,p,cfg.sigma2)) / (hp+hm);
    elseif hp > 0
        yp = y; yp(n) = yp(n) + hp;
        [Hp, Bp] = FIM_channel_and_RZF(yp, scenario, cfg);
        gradY(n) = (sum_rate(Hp,Bp,p,cfg.sigma2) - f0) / hp;
    elseif hm > 0
        ym = y; ym(n) = ym(n) - hm;
        [Hm, Bm] = FIM_channel_and_RZF(ym, scenario, cfg);
        gradY(n) = (f0 - sum_rate(Hm,Bm,p,cfg.sigma2)) / hm;
    end
end
end
