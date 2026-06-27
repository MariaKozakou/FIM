function cfg = FIM_DDPG_default_config()
%FIM_DDPG_DEFAULT_CONFIG  Configuration v13 — GEOMETRY-ONLY DRL + water-filling.
%
% SETUP: The DRL agent optimizes ONLY the FIM geometry y. The transmit
% power is set by iterative water-filling after each geometry update.
% This mirrors the AO benchmark (AO_FIM_geometry_wf), which also uses
% water-filling for power — so the comparison isolates geometry optimization.
%
% Action: N geometry controls only (no power outputs).
% Power: waterfilling_power(H(y), B(y), Pt, sigma2) after each geometry step.
%
% Geometry mode: 'gradient_prop' (proven stable, no Q-divergence in v11b).
%   Δy_n = mask_n · (grad_n/||grad||_2 · sqrt(N)) · maxGeometryStep
%   Step vanishes as gradient → 0 (natural convergence near optimum).

cfg.L  = 10;
cfg.K  = 4;
cfg.Nx = 4;
cfg.Nz = 4;
cfg.N  = cfg.Nx * cfg.Nz;

cfg.lambda = 1;
cfg.dx     = 0.5;
cfg.dz     = 0.5;
cfg.zeta   = 0.5;

cfg.sigma2           = 10^(-9.4);
cfg.Pt_dBm           = 10;
cfg.Pt               = 10^((cfg.Pt_dBm - 30) / 10);
cfg.C0               = 10^(-61.38 / 10);
cfg.pathLossExponent = 2.2;

cfg.Rmin  = 10;
cfg.Rmax  = 30;
cfg.H_BS  = 5;
cfg.H_UE  = 0;
cfg.rzfAlpha = [];

% ---- Power: water-filling (NOT learned by the actor) ----
cfg.powerMode = 'waterfilling';   % 'waterfilling' or 'learned'
cfg.wfIter    = 20;               % water-filling iterations per step

% ---- Geometry action ----
cfg.geometryActionMode = 'gradient_prop';
cfg.maxGeometryStep    = 0.05 * cfg.zeta;   % 2.5% of zeta with mask=0.5

% ---- Imperfect CSI training ----
% Train with CSI noise so the agent learns a robust geometry policy.
% rho_e_train = noise level during training.
% Set to a moderate value so the agent learns to handle noise
% without being too conservative under perfect CSI.
cfg.rho_e_train = 0.05; % 5% normalized CSI error during training — agent learns
                        % to map noisy H_obs → good geometry. Set 0 for perfect CSI.
cfg.quantizeGeometry = false;   % set true for quantized geometry experiment
cfg.Q = 4;                      % quantization levels (used if quantizeGeometry=true)

% ---- Gradient in observation ----
cfg.useGeometryGradient = true;
cfg.gradClip            = 5.0;

% ---- Episode structure ----
cfg.episodeMode        = 'fixed';
cfg.maxStepsPerEpisode = 30;
cfg.MaxEpisodes        = 5000;
cfg.baseSeed           = 42;

% ---- Observation ----
cfg.channelClip         = 10;
cfg.useFixedChannelNorm = true;

% ---- Reward ----
cfg.rewardMode  = 'baseline';
cfg.rewardScale = 0.20;
cfg.rewardClip  = 2.0;

% ---- TD3 hyperparameters ----
cfg.ActorLearnRate             = 1e-4;   % slower actor — critic must lead
cfg.CriticLearnRate            = 3e-4;
cfg.MiniBatchSize              = 64;
cfg.ExperienceBufferLength     = 1e5;
cfg.DiscountFactor             = 0.99;
cfg.TargetSmoothFactor         = 1e-3;   % REDUCED from 5e-3: slower target updates
cfg.ScoreAveragingWindowLength = 200;
cfg.UseParallel                = false;
cfg.Verbose                    = true;
cfg.Plots                      = "training-progress";

cfg.ExplorationStd           = 0.15;
cfg.ExplorationStdMin        = 0.01;
cfg.ExplorationDecay         = 5e-6;

% ---- Files ----
cfg.AgentFile           = "trained_FIM_DDPG_geomWF.mat";
cfg.SaveAgentDirectory  = "savedAgents_DDPG_geomWF";
cfg.validationSeedStart = 50000;
cfg.testSeedStart       = 100000;
end

% NOTE: For quantized geometry experiments, set these fields externally:
%   cfg.quantizeGeometry = true;
%   cfg.Q = 4;   % number of discrete levels
% Then the geometry action is quantized after each actor step.
% Default: continuous geometry (no quantization).
