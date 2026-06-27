function results = evaluate_checkpoint(agentFile, numTrials, rho_e)
%EVALUATE_CHECKPOINT  Quick evaluation: DRL vs AO under perfect or imperfect CSI.
%
% Usage:
%   evaluate_checkpoint()                    % perfect CSI, 50 channels
%   evaluate_checkpoint('agent.mat', 100)    % perfect CSI, 100 channels
%   evaluate_checkpoint('agent.mat', 100, 0.05)  % imperfect CSI rho_e=0.05
%
% With rho_e = 0 (default): both DRL and AO use H_true throughout.
% With rho_e > 0: DRL uses run_DRL_imperfect_csi (noisy H_obs in state,
%   true gradient, true reward); AO uses AO_FIM_imperfect_csi (noisy
%   gradient and line search). Both evaluated on H_true.

if nargin < 1 || isempty(agentFile)
    agentFile = FIM_DDPG_default_config().AgentFile;
end
if nargin < 2 || isempty(numTrials), numTrials = 50; end
if nargin < 3 || isempty(rho_e),     rho_e = 0;      end

cfg = FIM_DDPG_default_config();

fprintf('Loading agent from: %s\n', agentFile);
S = load(agentFile);
fn = fieldnames(S); agent = [];
for j = 1:numel(fn)
    if contains(lower(fn{j}),'agent'), agent = S.(fn{j}); break; end
end
assert(~isempty(agent), 'No agent found.');
fprintf('Agent type: %s  |  rho_e = %.3f\n', class(agent), rho_e);

seedStart = cfg.validationSeedStart;
nSteps    = 3 * cfg.maxStepsPerEpisode;

initial  = nan(numTrials,1);
drlRate  = nan(numTrials,1);
aoRate   = nan(numTrials,1);

aoOpts.maxAO   = cfg.maxStepsPerEpisode;
aoOpts.wfIter  = cfg.wfIter;
aoOpts.verbose = false;
y0 = 0.5 * cfg.zeta * ones(cfg.N, 1);

for ii = 1:numTrials
    sc = generate_FIM_scenario(cfg, seedStart + ii - 1);

    if rho_e == 0
        % Perfect CSI: DRL and AO both use H_true.
        d = run_FIM_DDPG_policy(agent, sc, cfg, nSteps);
        ao = AO_FIM_geometry_wf(sc.x_n, sc.z_n, sc.theta, sc.phi, ...
            sc.coe_true, cfg.Pt, cfg.sigma2, cfg.zeta, aoOpts);
    else
        % Imperfect CSI: DRL sees noisy H_obs; AO uses noisy gradient.
        d  = run_DRL_imperfect_csi(agent, sc, cfg, rho_e, nSteps);
        ao = AO_FIM_imperfect_csi(sc, y0, cfg.Pt, cfg.sigma2, ...
            cfg.zeta, rho_e, cfg, aoOpts);
    end

    initial(ii)  = d.initialRate;
    drlRate(ii)  = d.sumRate;
    aoRate(ii)   = ao.sumRate;
end

fprintf('\n--- Checkpoint Evaluation (%d channels, rho_e=%.3f) ---\n', ...
    numTrials, rho_e);
fprintf('Mean Initial : %.4f bit/s/Hz\n',  mean(initial));
fprintf('Mean DRL     : %.4f bit/s/Hz\n',  mean(drlRate));
fprintf('Mean AO (%2d) : %.4f bit/s/Hz\n', cfg.maxStepsPerEpisode, mean(aoRate));
fprintf('DRL/AO ratio : %.4f\n',  mean(drlRate ./ aoRate));
fprintf('DRL > Initial: %.0f%%\n', 100*mean(drlRate > initial));
fprintf('DRL > AO     : %.0f%%\n', 100*mean(drlRate > aoRate));

results.initial = initial;
results.drl     = drlRate;
results.ao      = aoRate;
results.ratio   = mean(drlRate ./ aoRate);
results.rho_e   = rho_e;
end
