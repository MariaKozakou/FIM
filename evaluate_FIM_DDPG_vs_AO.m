function result = evaluate_FIM_DDPG_vs_AO(seed)
%EVALUATE_FIM_DDPG_VS_AO  Fair single-channel comparison of DDPG vs AO.
%
% Both methods start from identical initial conditions:
%   y0 = zeta/2 * ones(N,1)  (midpoint geometry)
%   p0 = Pt/K  * ones(K,1)   (equal power)
%
% AO_matched runs the same number of outer iterations as DDPG steps.
% AO_full    runs 300 iterations as a best-achievable reference.

if nargin < 1, seed = 12345; end
cfg = FIM_DDPG_default_config();
if ~isfile(cfg.AgentFile)
    error('Missing %s. Run train_FIM_DDPG_classic first.', cfg.AgentFile);
end
S = load(cfg.AgentFile, 'agent');
scenario = generate_FIM_scenario(cfg, seed);

% ---- DDPG rollout ----
tD   = tic;
ddpg = run_FIM_DDPG_policy(S.agent, scenario, cfg);
ddpgRuntime = toc(tD);

% Shared AO starting point — same as DDPG.
baseOpts.y0      = 0.5 * cfg.zeta * ones(cfg.N, 1);
baseOpts.p0      = (cfg.Pt / cfg.K) * ones(cfg.K, 1);
baseOpts.verbose = false;

% ---- AO matched budget ----
optsM       = baseOpts;
optsM.maxAO = cfg.maxStepsPerEpisode;
tM = tic;
aoM = AO_FIM_sumrate(scenario.x_n, scenario.z_n, scenario.theta, ...
    scenario.phi, scenario.coe_true, cfg.Pt, cfg.sigma2, cfg.zeta, optsM);
aoMatchRuntime = toc(tM);

% ---- AO full budget ----
optsF       = baseOpts;
optsF.maxAO = 300;
tF = tic;
aoF = AO_FIM_sumrate(scenario.x_n, scenario.z_n, scenario.theta, ...
    scenario.phi, scenario.coe_true, cfg.Pt, cfg.sigma2, cfg.zeta, optsF);
aoFullRuntime = toc(tF);

fprintf('\nDDPG VS AO — seed %d\n', seed);
fprintf('Initial rate          : %.6f bit/s/Hz\n', ddpg.initialRate);
fprintf('DDPG  (%2d steps)      : %.6f bit/s/Hz  [%.3e s]\n', ...
    cfg.maxStepsPerEpisode, ddpg.sumRate, ddpgRuntime);
fprintf('AO    (%2d iter, match): %.6f bit/s/Hz  [%.3e s]\n', ...
    cfg.maxStepsPerEpisode, aoM.sumRate, aoMatchRuntime);
fprintf('AO    (300 iter, full): %.6f bit/s/Hz  [%.3e s]\n', ...
    aoF.sumRate, aoFullRuntime);
fprintf('DDPG / AO_matched     : %.4f\n', ddpg.sumRate / max(aoM.sumRate, eps));
fprintf('DDPG / AO_full        : %.4f\n', ddpg.sumRate / max(aoF.sumRate, eps));

vals   = [ddpg.initialRate  ddpg.sumRate  aoM.sumRate  aoF.sumRate];
labels = {'Initial', sprintf('DDPG\n(%d steps)', cfg.maxStepsPerEpisode), ...
          sprintf('AO\n(%d iter)', cfg.maxStepsPerEpisode), 'AO\n(300 iter)'};

figure('Name', 'DDPG vs AO (fair budget)');
b = bar(vals);
b.FaceColor = 'flat';
b.CData = [0.5 0.5 0.5; 0.2 0.4 0.8; 0.2 0.7 0.3; 0.9 0.5 0.1];
set(gca, 'XTickLabel', labels);
ylabel('Sum spectral efficiency [bit/s/Hz]');
title(sprintf('DDPG vs AO — seed %d (same start y=\\zeta/2)', seed));
grid on;

result.initial       = ddpg.initialRate;
result.ddpg          = ddpg;
result.ao_matched    = aoM;
result.ao_full       = aoF;
result.ddpgRuntime   = ddpgRuntime;
result.aoMatchRuntime = aoMatchRuntime;
result.aoFullRuntime  = aoFullRuntime;
end
