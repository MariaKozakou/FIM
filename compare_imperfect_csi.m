function results = compare_imperfect_csi(agentFile, numTrials, rhoVec)
%COMPARE_IMPERFECT_CSI  DRL vs AO under imperfect CSI.
%
% Sweeps over CSI error levels rho_e and compares:
%   - DRL (geometry-only + water-filling, trained with noise)
%   - AO  (geometry-only + water-filling, operates on noisy channel)
%
% Both are evaluated on the TRUE channel for fair comparison.
%
% Usage:
%   compare_imperfect_csi('savedAgents_DDPG_geomWF/Agent500.mat', 100)
%   compare_imperfect_csi('trained_FIM_DDPG_geomWF.mat', 200, [0 0.01 0.05 0.1 0.2])

cfg = FIM_DDPG_default_config();

if nargin < 1 || isempty(agentFile), agentFile = cfg.AgentFile; end
if nargin < 2 || isempty(numTrials), numTrials = 100; end
if nargin < 3 || isempty(rhoVec)
    rhoVec = [0, 0.01, 0.05, 0.10, 0.20];
end

assert(isfile(agentFile), 'Agent file not found: %s', agentFile);
S = load(agentFile);
fn = fieldnames(S);
agent = [];
for j = 1:numel(fn)
    if contains(lower(fn{j}),'agent'), agent = S.(fn{j}); break; end
end
assert(~isempty(agent), 'No agent found.');
fprintf('Loaded: %s (%s)\n\n', agentFile, class(agent));

nRho    = numel(rhoVec);
nSteps  = 3 * cfg.maxStepsPerEpisode;   % 90 steps
aoIter  = cfg.maxStepsPerEpisode;       % 30 iter (matched budget)

rateDRL = nan(nRho, numTrials);
rateAO  = nan(nRho, numTrials);

y0 = 0.5 * cfg.zeta * ones(cfg.N, 1);
aoOpts.maxAO   = aoIter;
aoOpts.wfIter  = cfg.wfIter;
aoOpts.verbose = false;

for ri = 1:nRho
    rho_e = rhoVec(ri);
    fprintf('rho_e = %.2f  ', rho_e);

    for ii = 1:numTrials
        sc = generate_FIM_scenario(cfg, cfg.validationSeedStart + ii - 1);

        % DRL under imperfect CSI.
        drl = run_DRL_imperfect_csi(agent, sc, cfg, rho_e, nSteps);
        rateDRL(ri, ii) = drl.sumRate;

        % AO under imperfect CSI.
        ao = AO_FIM_imperfect_csi(sc, y0, cfg.Pt, cfg.sigma2, ...
            cfg.zeta, rho_e, cfg, aoOpts);
        rateAO(ri, ii) = ao.sumRate;
    end

    fprintf('DRL=%.4f  AO=%.4f  DRL/AO=%.4f  DRL>AO: %.0f%%\n', ...
        mean(rateDRL(ri,:)), mean(rateAO(ri,:)), ...
        mean(rateDRL(ri,:)./rateAO(ri,:)), ...
        100*mean(rateDRL(ri,:) > rateAO(ri,:)));
end

% ---- Summary table ----
fprintf('\n%s\n', repmat('=',1,65));
fprintf('%-8s  %-10s  %-10s  %-8s  %-8s\n', ...
    'rho_e', 'DRL', 'AO', 'DRL/AO', 'DRL>AO');
fprintf('%s\n', repmat('-',1,65));
for ri = 1:nRho
    fprintf('%-8.3f  %-10.4f  %-10.4f  %-8.4f  %-8.1f%%\n', ...
        rhoVec(ri), mean(rateDRL(ri,:)), mean(rateAO(ri,:)), ...
        mean(rateDRL(ri,:)./rateAO(ri,:)), ...
        100*mean(rateDRL(ri,:) > rateAO(ri,:)));
end
fprintf('%s\n', repmat('=',1,65));

% ---- Figure: rate vs rho_e ----
meanDRL = mean(rateDRL, 2);
meanAO  = mean(rateAO,  2);

figure('Name','DRL vs AO: Imperfect CSI');
plot(rhoVec, meanDRL, 'b-o', 'LineWidth', 2, 'MarkerSize', 8); hold on;
plot(rhoVec, meanAO,  'r-s', 'LineWidth', 2, 'MarkerSize', 8);
xlabel('CSI error variance \rho_e');
ylabel('Mean sum spectral efficiency [bit/s/Hz]');
title(sprintf('Imperfect CSI: DRL vs AO (%d channels)', numTrials));
legend('TD3 (geometry-only, WF power)', ...
       sprintf('AO (%d iter, WF power)', aoIter), ...
       'Location', 'southwest');
grid on;
xlim([-0.01, max(rhoVec)+0.01]);

% ---- Figure: DRL/AO ratio vs rho_e ----
figure('Name','DRL/AO ratio vs CSI error');
ratioMean = mean(rateDRL ./ rateAO, 2);
plot(rhoVec, ratioMean * 100, 'k-^', 'LineWidth', 2, 'MarkerSize', 8);
yline(100, 'r--', 'AO baseline', 'LineWidth', 1.5);
xlabel('CSI error variance \rho_e');
ylabel('DRL / AO performance [%]');
title('DRL robustness advantage under imperfect CSI');
grid on;
ylim([90 105]);

results.rhoVec  = rhoVec;
results.rateDRL = rateDRL;
results.rateAO  = rateAO;
results.meanDRL = meanDRL;
results.meanAO  = meanAO;
end
