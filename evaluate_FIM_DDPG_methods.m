function results = evaluate_FIM_DDPG_methods(dataset, numTrials)
%EVALUATE_FIM_DDPG_METHODS  Fair comparison of DDPG vs AO on unseen channels.
%
% FIX: AO is run with a compute budget matched to DDPG so the comparison
% is fair in terms of online computation.  We report three AO variants:
%   - AO_matched : same number of iterations as DDPG rollout steps
%   - AO_full    : 300 iterations (best achievable by AO, for reference)
%
% The bar chart now shows: Initial | DDPG | AO_matched | AO_full

if nargin < 1, dataset = "validation"; end
if nargin < 2
    if string(dataset) == "test", numTrials = 500; else, numTrials = 100; end
end

cfg = FIM_DDPG_default_config();
if ~isfile(cfg.AgentFile)
    error('Missing %s. Run train_FIM_DDPG_classic first.', cfg.AgentFile);
end
S = load(cfg.AgentFile, 'agent');

if string(dataset) == "test"
    seedStart = cfg.testSeedStart;
else
    seedStart = cfg.validationSeedStart;
end

% Matched AO budget: same number of "outer" iterations as DDPG steps.
% AO each iteration does: one power optimisation + one geometry gradient step.
% This is roughly equivalent to one DDPG step (one actor forward pass +
% one geometry update).
matchedIter = cfg.maxStepsPerEpisode;   % e.g. 20

initial     = nan(numTrials, 1);
ddpgRate    = nan(numTrials, 1);
aoRateMatch = nan(numTrials, 1);
aoRateFull  = nan(numTrials, 1);
tDDPG       = nan(numTrials, 1);
tAOmatch    = nan(numTrials, 1);
tAOfull     = nan(numTrials, 1);

% Common AO options (same start point as DDPG: y=zeta/2, equal power).
baseOpts.y0      = 0.5 * cfg.zeta * ones(cfg.N, 1);
baseOpts.p0      = (cfg.Pt / cfg.K) * ones(cfg.K, 1);
baseOpts.verbose = false;

for ii = 1:numTrials
    scenario = generate_FIM_scenario(cfg, seedStart + ii - 1);

    % ---- DDPG rollout ----
    t0 = tic;
    d  = run_FIM_DDPG_policy(S.agent, scenario, cfg);
    tDDPG(ii)    = toc(t0);
    initial(ii)  = d.initialRate;
    ddpgRate(ii) = d.sumRate;

    % ---- AO matched budget ----
    optsM         = baseOpts;
    optsM.maxAO   = matchedIter;
    t0 = tic;
    aM = AO_FIM_sumrate(scenario.x_n, scenario.z_n, scenario.theta, ...
        scenario.phi, scenario.coe_true, cfg.Pt, cfg.sigma2, cfg.zeta, optsM);
    tAOmatch(ii)    = toc(t0);
    aoRateMatch(ii) = aM.sumRate;

    % ---- AO full budget (reference upper bound) ----
    optsF         = baseOpts;
    optsF.maxAO   = 300;
    t0 = tic;
    aF = AO_FIM_sumrate(scenario.x_n, scenario.z_n, scenario.theta, ...
        scenario.phi, scenario.coe_true, cfg.Pt, cfg.sigma2, cfg.zeta, optsF);
    tAOfull(ii)    = toc(t0);
    aoRateFull(ii) = aF.sumRate;

    if mod(ii, 10) == 0 || ii == numTrials
        fprintf('%s: %d/%d  DDPG=%.3f  AO_match=%.3f  AO_full=%.3f\n', ...
            upper(string(dataset)), ii, numTrials, ...
            ddpgRate(ii), aoRateMatch(ii), aoRateFull(ii));
    end
end

ratio_match = ddpgRate ./ max(aoRateMatch, eps);
ratio_full  = ddpgRate ./ max(aoRateFull,  eps);

fprintf('\n%s SUMMARY (%d unseen channels)\n', upper(string(dataset)), numTrials);
fprintf('Mean Initial rate          : %.6f bit/s/Hz\n', mean(initial));
fprintf('Mean DDPG rate             : %.6f bit/s/Hz\n', mean(ddpgRate));
fprintf('Mean AO (matched, %d it.)  : %.6f bit/s/Hz\n', matchedIter, mean(aoRateMatch));
fprintf('Mean AO (full, 300 it.)    : %.6f bit/s/Hz\n', mean(aoRateFull));
fprintf('Mean DDPG/AO_matched ratio : %.4f\n', mean(ratio_match));
fprintf('Mean DDPG/AO_full ratio    : %.4f\n', mean(ratio_full));
fprintf('DDPG beats Initial         : %.2f %%\n', 100*mean(ddpgRate > initial));
fprintf('DDPG beats AO_matched      : %.2f %%\n', 100*mean(ddpgRate > aoRateMatch));
fprintf('Mean DDPG runtime [s]      : %.4e\n', mean(tDDPG));
fprintf('Mean AO_matched runtime[s] : %.4e\n', mean(tAOmatch));
fprintf('Mean AO_full runtime [s]   : %.4e\n', mean(tAOfull));

% ---- Figure: fair comparison ----
vals   = [mean(initial) mean(ddpgRate) mean(aoRateMatch) mean(aoRateFull)];
labels = {'Initial', sprintf('DDPG\n(%d steps)',cfg.maxStepsPerEpisode), ...
          sprintf('AO\n(%d iter)',matchedIter), 'AO\n(300 iter, ref)'};

figure('Name', sprintf('%s: DDPG vs AO (fair budget)', dataset));
b = bar(vals);
b.FaceColor = 'flat';
b.CData = [0.5 0.5 0.5; 0.2 0.4 0.8; 0.2 0.7 0.3; 0.9 0.5 0.1];
set(gca, 'XTickLabel', labels);
ylabel('Mean sum spectral efficiency [bit/s/Hz]');
title(sprintf('%s: DDPG vs AO (same start y=\\zeta/2)', dataset));
grid on;

results.dataset      = string(dataset);
results.initial      = initial;
results.ddpg         = ddpgRate;
results.ao_matched   = aoRateMatch;
results.ao_full      = aoRateFull;
results.ratio_match  = ratio_match;
results.ratio_full   = ratio_full;
results.ddpgRuntime  = tDDPG;
results.aoMatchRuntime = tAOmatch;
results.aoFullRuntime  = tAOfull;
end
