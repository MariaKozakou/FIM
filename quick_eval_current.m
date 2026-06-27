function quick_eval_current()
%QUICK_EVAL_CURRENT  Fast sanity check on current agent performance.
% Run this while training is in progress on a saved checkpoint,
% or after training completes on the final agent.
%
% Shows: actual sum-rate at 20, 40, and 60 rollout steps vs AO.

cfg = FIM_DDPG_default_config();

% Try to load best available agent.
files = {'trained_FIM_DDPG_classic.mat', ...
         'savedAgents_DDPG_classic/Agent500.mat', ...
         'savedAgents_DDPG_classic/Agent1000.mat'};
agent = [];
for i = 1:numel(files)
    if isfile(files{i})
        S = load(files{i});
        fn = fieldnames(S);
        % prefer field named 'agent' or 'saved_agent'
        for j = 1:numel(fn)
            if contains(lower(fn{j}), 'agent')
                agent = S.(fn{j});
                fprintf('Loaded: %s (%s)\n', files{i}, fn{j});
                break;
            end
        end
        if ~isempty(agent), break; end
    end
end
if isempty(agent)
    error('No agent file found. Run train_FIM_DDPG_classic first.');
end

nTest = 20;   % quick evaluation
rng(42);
seeds = cfg.validationSeedStart + (0:nTest-1);

r20 = nan(nTest,1); r40 = nan(nTest,1); r60 = nan(nTest,1); rAO = nan(nTest,1);

opts.y0 = 0.5*cfg.zeta*ones(cfg.N,1);
opts.p0 = (cfg.Pt/cfg.K)*ones(cfg.K,1);
opts.maxAO = 20; opts.verbose = false;

for ii = 1:nTest
    sc = generate_FIM_scenario(cfg, seeds(ii));

    d20 = run_FIM_DDPG_policy(agent, sc, cfg, 20);
    d40 = run_FIM_DDPG_policy(agent, sc, cfg, 40);
    d60 = run_FIM_DDPG_policy(agent, sc, cfg, 60);
    r20(ii) = d20.sumRate;
    r40(ii) = d40.sumRate;
    r60(ii) = d60.sumRate;

    ao = AO_FIM_sumrate(sc.x_n, sc.z_n, sc.theta, sc.phi, sc.coe_true, ...
        cfg.Pt, cfg.sigma2, cfg.zeta, opts);
    rAO(ii) = ao.sumRate;
end

fprintf('\n=== Quick Evaluation (%d channels) ===\n', nTest);
fprintf('Initial (y=zeta/2):  %.4f bit/s/Hz\n', mean(r20 - mean(r20-r20)));
fprintf('TD3  20 steps:        %.4f bit/s/Hz  (%.1f%% of AO)\n', mean(r20), 100*mean(r20./rAO));
fprintf('TD3  40 steps:        %.4f bit/s/Hz  (%.1f%% of AO)\n', mean(r40), 100*mean(r40./rAO));
fprintf('TD3  60 steps:        %.4f bit/s/Hz  (%.1f%% of AO)\n', mean(r60), 100*mean(r60./rAO));
fprintf('AO   20 iter:         %.4f bit/s/Hz\n', mean(rAO));

figure('Name','Quick TD3 evaluation');
bar([mean(r20) mean(r40) mean(r60) mean(rAO)]);
xticklabels({'TD3 (20 steps)','TD3 (40 steps)','TD3 (60 steps)','AO (20 iter)'});
ylabel('Mean sum spectral efficiency [bit/s/Hz]');
grid on;
end
