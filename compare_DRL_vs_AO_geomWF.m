function results = compare_DRL_vs_AO_geomWF(numTrials, agentFile)
%COMPARE_DRL_VS_AO_GEOMWF  Geometry-only DRL vs AO, both with water-filling.
%
% DRL is evaluated with MULTI-START: the rollout is run from nStarts
% different initial geometries (random + midpoint), and the best result
% is kept. This gives DRL the same multi-start advantage that AO uses.
%
% Comparison:
%   Initial      - y=zeta/2, water-filling power (no optimization)
%   DRL          - single start from y=zeta/2, 90 rollout steps
%   DRL-multi    - nStarts random starts, each 90 steps, keep best
%   AO_matched   - gradient ascent + WF, 30 iterations (= DRL training horizon)
%   AO_full      - gradient ascent + WF, 300 iterations (best AO can do)

if nargin < 1 || isempty(numTrials), numTrials = 100; end

cfg = FIM_DDPG_default_config();

if nargin < 2 || isempty(agentFile)
    agentFile = cfg.AgentFile;
end
assert(isfile(agentFile), 'Agent file not found: %s', agentFile);
S = load(agentFile);
fn = fieldnames(S);
agent = [];
for j = 1:numel(fn)
    if contains(lower(fn{j}), 'agent'), agent = S.(fn{j}); break; end
end
assert(~isempty(agent), 'No agent found in %s', agentFile);
fprintf('Loaded: %s (%s)\n', agentFile, class(agent));

seedStart    = cfg.validationSeedStart;
matchedIter  = cfg.maxStepsPerEpisode;
nRollout     = 3 * cfg.maxStepsPerEpisode;   % 90 steps per start
nStarts      = 5;    % multi-start: midpoint + 4 random geometries

rng(0);   % reproducible random starts

initial   = nan(numTrials,1);
drlSingle = nan(numTrials,1);
drlMulti  = nan(numTrials,1);
aoMatch   = nan(numTrials,1);
aoFull    = nan(numTrials,1);
tSingle   = nan(numTrials,1);
tMulti    = nan(numTrials,1);
tAOmatch  = nan(numTrials,1);
tAOfull   = nan(numTrials,1);

aoBase.wfIter  = cfg.wfIter;
aoBase.verbose = false;

for ii = 1:numTrials
    sc = generate_FIM_scenario(cfg, seedStart + ii - 1);

    % ---- Initial rate (y=zeta/2, water-filling) ----
    y0 = 0.5 * cfg.zeta * ones(cfg.N, 1);
    [H0, B0] = FIM_channel_and_RZF(y0, sc, cfg);
    p0 = waterfilling_power(H0, B0, cfg.Pt, cfg.sigma2, cfg.wfIter);
    initial(ii) = sum_rate(H0, B0, p0, cfg.sigma2);

    % ---- DRL single start ----
    t0 = tic;
    d = run_FIM_DDPG_policy(agent, sc, cfg, nRollout);
    tSingle(ii) = toc(t0);
    drlSingle(ii) = d.sumRate;

    % ---- DRL multi-start ----
    t0 = tic;
    bestMulti = d.sumRate;   % include the midpoint start

    % Generate nStarts-1 additional random starting geometries.
    for s = 1:nStarts-1
        % Random geometry: uniform in [0, zeta].
        yStart = rand(cfg.N, 1) * cfg.zeta;
        dS = run_FIM_DDPG_policy_from(agent, sc, cfg, yStart, nRollout);
        if dS.sumRate > bestMulti
            bestMulti = dS.sumRate;
        end
    end
    tMulti(ii) = toc(t0) + tSingle(ii);   % total time for all starts
    drlMulti(ii) = bestMulti;

    % ---- AO matched (same starting point as DRL single start) ----
    oM = aoBase; oM.maxAO = matchedIter;
    oM.y0 = y0;
    t0 = tic;
    aM = AO_FIM_geometry_wf(sc.x_n, sc.z_n, sc.theta, sc.phi, sc.coe_true, ...
        cfg.Pt, cfg.sigma2, cfg.zeta, oM);
    tAOmatch(ii) = toc(t0);
    aoMatch(ii) = aM.sumRate;

    % ---- AO full ----
    oF = aoBase; oF.maxAO = 300; oF.y0 = y0;
    t0 = tic;
    aF = AO_FIM_geometry_wf(sc.x_n, sc.z_n, sc.theta, sc.phi, sc.coe_true, ...
        cfg.Pt, cfg.sigma2, cfg.zeta, oF);
    tAOfull(ii) = toc(t0);
    aoFull(ii) = aF.sumRate;

    if mod(ii,10)==0 || ii==numTrials
        fprintf('%3d/%d  DRL=%.4f  DRL-multi=%.4f  AO_m=%.4f  AO_full=%.4f\n', ...
            ii, numTrials, drlSingle(ii), drlMulti(ii), aoMatch(ii), aoFull(ii));
    end
end

fprintf('\n===== GEOMETRY-ONLY DRL vs AO (water-filling power) =====\n');
fprintf('Channels evaluated          : %d\n', numTrials);
fprintf('DRL rollout steps per start : %d\n', nRollout);
fprintf('DRL multi-start count       : %d\n', nStarts);
fprintf('\n');
fprintf('%-28s %.4f bit/s/Hz\n', 'Mean Initial rate',        mean(initial));
fprintf('%-28s %.4f bit/s/Hz\n', 'Mean DRL (single start)',  mean(drlSingle));
fprintf('%-28s %.4f bit/s/Hz\n', 'Mean DRL (multi-start)',   mean(drlMulti));
fprintf('%-28s %.4f bit/s/Hz  [matched budget]\n', ...
    sprintf('Mean AO (%d iter)',matchedIter),                 mean(aoMatch));
fprintf('%-28s %.4f bit/s/Hz  [reference]\n', ...
    'Mean AO (300 iter, full)',                               mean(aoFull));
fprintf('\n');
fprintf('DRL-single / AO_matched     : %.4f\n', mean(drlSingle./aoMatch));
fprintf('DRL-multi  / AO_matched     : %.4f\n', mean(drlMulti./aoMatch));
fprintf('DRL-single / AO_full        : %.4f\n', mean(drlSingle./aoFull));
fprintf('DRL-multi  / AO_full        : %.4f\n', mean(drlMulti./aoFull));
fprintf('\n');
fprintf('DRL-single beats Initial    : %.1f%%\n', 100*mean(drlSingle > initial));
fprintf('DRL-multi  beats Initial    : %.1f%%\n', 100*mean(drlMulti  > initial));
fprintf('DRL-single beats AO_matched : %.1f%%\n', 100*mean(drlSingle > aoMatch));
fprintf('DRL-multi  beats AO_matched : %.1f%%\n', 100*mean(drlMulti  > aoMatch));
fprintf('DRL-single beats AO_full    : %.1f%%\n', 100*mean(drlSingle > aoFull));
fprintf('DRL-multi  beats AO_full    : %.1f%%\n', 100*mean(drlMulti  > aoFull));
fprintf('\n');
fprintf('Mean DRL-single runtime [s] : %.4e\n', mean(tSingle));
fprintf('Mean DRL-multi  runtime [s] : %.4e  (%d starts)\n', mean(tMulti), nStarts);
fprintf('Mean AO_matched runtime [s] : %.4e\n', mean(tAOmatch));
fprintf('Mean AO_full    runtime [s] : %.4e\n', mean(tAOfull));

% ---- Figure ----
vals = [mean(initial) mean(drlSingle) mean(drlMulti) mean(aoMatch) mean(aoFull)];
figure('Name','Geometry-only: DRL vs AO (water-filling power)');
b = bar(vals); b.FaceColor = 'flat';
b.CData = [0.5 0.5 0.5; 0.2 0.4 0.8; 0.1 0.6 0.9; 0.2 0.7 0.3; 0.9 0.5 0.1];
set(gca, 'XTickLabel', {'Initial', 'DRL', 'DRL\newline(multi-start)', ...
    sprintf('AO\n(%d iter)',matchedIter), 'AO\n(300 iter)'});
ylabel('Mean sum spectral efficiency [bit/s/Hz]');
title(sprintf('Geometry-only (WF power): DRL vs AO — %d channels', numTrials));
grid on;

results.initial   = initial;
results.drlSingle = drlSingle;
results.drlMulti  = drlMulti;
results.aoMatch   = aoMatch;
results.aoFull    = aoFull;
results.tSingle   = tSingle;
results.tMulti    = tMulti;
results.tAOmatch  = tAOmatch;
results.tAOfull   = tAOfull;
end
