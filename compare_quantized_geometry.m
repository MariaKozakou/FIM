function results = compare_quantized_geometry(agentFile, numTrials, Qvec)
%COMPARE_QUANTIZED_GEOMETRY  DRL vs benchmarks for quantized FIM geometry.
%
% Compares four methods across quantization levels Q:
%   1. Continuous AO        — upper bound (no quantization)
%   2. Round-AO             — run continuous AO, round to nearest discrete level
%   3. Greedy CD            — coordinate descent over discrete levels (fair benchmark)
%   4. DRL (quantized)      — TD3 with geometry quantized after each action
%
% The DRL agent was trained with continuous geometry (existing agent).
% At test time the geometry is projected to the nearest discrete level.
% This tests zero-shot generalization to the quantized setting.
%
% For best results, retrain with cfg.quantizeGeometry=true and cfg.Q=<target>.
%
% Usage:
%   compare_quantized_geometry('savedAgents_DDPG_geomWF/Agent500.mat', 100)
%   compare_quantized_geometry('trained_FIM_DDPG_geomWF.mat', 200, [2 4 8 16])

cfg = FIM_DDPG_default_config();

if nargin < 1 || isempty(agentFile), agentFile = cfg.AgentFile; end
if nargin < 2 || isempty(numTrials), numTrials = 100; end
if nargin < 3 || isempty(Qvec),      Qvec = [2, 4, 8, 16]; end

assert(isfile(agentFile), 'Agent file not found: %s', agentFile);
S = load(agentFile);
fn = fieldnames(S); agent = [];
for j = 1:numel(fn)
    if contains(lower(fn{j}),'agent'), agent = S.(fn{j}); break; end
end
assert(~isempty(agent));
fprintf('Loaded: %s (%s)\n\n', agentFile, class(agent));

nQ       = numel(Qvec);
nSteps   = 3 * cfg.maxStepsPerEpisode;
aoIter   = cfg.maxStepsPerEpisode;
seedStart = cfg.validationSeedStart;

rateContAO  = nan(numTrials, 1);
rateRoundAO = nan(nQ, numTrials);
rateGreedyCD = nan(nQ, numTrials);
rateDRL     = nan(nQ, numTrials);

aoOpts.wfIter = cfg.wfIter; aoOpts.verbose = false; aoOpts.maxAO = aoIter;
aoOpts.y0 = 0.5*cfg.zeta*ones(cfg.N,1);

fprintf('Computing continuous AO baseline...\n');
for ii = 1:numTrials
    sc = generate_FIM_scenario(cfg, seedStart+ii-1);
    ao = AO_FIM_geometry_wf(sc.x_n, sc.z_n, sc.theta, sc.phi, sc.coe_true, ...
        cfg.Pt, cfg.sigma2, cfg.zeta, aoOpts);
    rateContAO(ii) = ao.sumRate;
end
fprintf('Continuous AO: %.4f bit/s/Hz\n\n', mean(rateContAO));

for qi = 1:nQ
    Q = Qvec(qi);
    fprintf('Q=%d (%d-bit):\n', Q, ceil(log2(Q)));

    cdOpts.maxSweep = 5; cdOpts.wfIter = cfg.wfIter; cdOpts.verbose = false;

    for ii = 1:numTrials
        sc = generate_FIM_scenario(cfg, seedStart+ii-1);

        % ---- Round-AO ----
        ao = AO_FIM_geometry_wf(sc.x_n, sc.z_n, sc.theta, sc.phi, sc.coe_true, ...
            cfg.Pt, cfg.sigma2, cfg.zeta, aoOpts);
        yRounded = quantize_geometry(ao.y, Q, cfg.zeta);
        alpha = cfg.K * cfg.sigma2 / max(cfg.Pt,eps);
        H = Y2channel(sc.x_n, yRounded, sc.z_n, sc.theta, sc.phi, sc.coe_true);
        B = RZF_directions(H, alpha);
        p = waterfilling_power(H, B, cfg.Pt, cfg.sigma2, cfg.wfIter);
        rateRoundAO(qi,ii) = sum_rate(H, B, p, cfg.sigma2);

        % ---- Greedy CD ----
        cd = greedy_CD_geometry(sc, Q, cfg.Pt, cfg.sigma2, cfg.zeta, cfg, cdOpts);
        rateGreedyCD(qi,ii) = cd.sumRate;

        % ---- DRL with quantization ----
        cfg_q = cfg;
        cfg_q.quantizeGeometry = true;
        cfg_q.Q = Q;
        d = run_FIM_DDPG_policy(agent, sc, cfg_q, nSteps);
        rateDRL(qi,ii) = d.sumRate;
    end

    fprintf('  Round-AO:  %.4f  Greedy-CD: %.4f  DRL: %.4f\n', ...
        mean(rateRoundAO(qi,:)), mean(rateGreedyCD(qi,:)), mean(rateDRL(qi,:)));
    fprintf('  DRL/RoundAO: %.4f   DRL/GreedyCD: %.4f\n', ...
        mean(rateDRL(qi,:))/mean(rateRoundAO(qi,:)), ...
        mean(rateDRL(qi,:))/mean(rateGreedyCD(qi,:)));
    fprintf('  DRL beats Round-AO: %.0f%%   DRL beats Greedy-CD: %.0f%%\n\n', ...
        100*mean(rateDRL(qi,:)>rateRoundAO(qi,:)), ...
        100*mean(rateDRL(qi,:)>rateGreedyCD(qi,:)));
end

% ---- Summary table ----
fprintf('\n%s\n', repmat('=',1,72));
fprintf('%-6s  %-10s  %-10s  %-10s  %-10s\n', ...
    'Q', 'Cont-AO', 'Round-AO', 'Greedy-CD', 'DRL');
fprintf('%s\n', repmat('-',1,72));
for qi = 1:nQ
    fprintf('%-6d  %-10.4f  %-10.4f  %-10.4f  %-10.4f\n', ...
        Qvec(qi), mean(rateContAO), mean(rateRoundAO(qi,:)), ...
        mean(rateGreedyCD(qi,:)), mean(rateDRL(qi,:)));
end
fprintf('%s\n', repmat('=',1,72));

% ---- Figure ----
figure('Name','Quantized Geometry: DRL vs Benchmarks');
meanRoundAO   = mean(rateRoundAO, 2);
meanGreedyCD  = mean(rateGreedyCD, 2);
meanDRL       = mean(rateDRL, 2);
contAO_line   = mean(rateContAO) * ones(nQ,1);

plot(1:nQ, contAO_line,  'k--',  'LineWidth', 2); hold on;
plot(1:nQ, meanRoundAO,  'r-s',  'LineWidth', 2, 'MarkerSize', 8);
plot(1:nQ, meanGreedyCD, 'g-^',  'LineWidth', 2, 'MarkerSize', 8);
plot(1:nQ, meanDRL,      'b-o',  'LineWidth', 2, 'MarkerSize', 8);
set(gca, 'XTick', 1:nQ, 'XTickLabel', arrayfun(@(q) sprintf('Q=%d',q), Qvec, 'UniformOutput', false));
ylabel('Mean sum spectral efficiency [bit/s/Hz]');
title(sprintf('Quantized FIM Geometry (%d channels)', numTrials));
legend('Continuous AO (no quantization)', 'Round-AO', ...
       'Greedy CD (discrete optimal)', 'TD3 DRL', 'Location', 'southeast');
grid on;

results.Qvec        = Qvec;
results.rateContAO  = rateContAO;
results.rateRoundAO = rateRoundAO;
results.rateGreedyCD = rateGreedyCD;
results.rateDRL     = rateDRL;
end
