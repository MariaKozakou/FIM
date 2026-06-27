function [env, obsInfo, actInfo] = create_FIM_DDPG_environment(cfg)
%CREATE_FIM_DDPG_ENVIRONMENT  v13: geometry-only action + water-filling power.

if cfg.N ~= cfg.Nx * cfg.Nz
    error('cfg.N must equal cfg.Nx*cfg.Nz.');
end

% Observation: 1 + K + N + 2*N*K [+ N gradient]
obsDim = 1 + cfg.K + cfg.N + 2*cfg.N*cfg.K;
if isfield(cfg,'useGeometryGradient') && cfg.useGeometryGradient
    obsDim = obsDim + cfg.N;
end

% Action dimension.
waterfilling = isfield(cfg,'powerMode') && strcmp(cfg.powerMode,'waterfilling');
if waterfilling
    % Geometry-only.
    switch cfg.geometryActionMode
        case 'gradient_step', actDim = 1;
        otherwise,            actDim = cfg.N;
    end
else
    switch cfg.geometryActionMode
        case 'gradient_step',       actDim = cfg.K + 1;
        case 'gradient_plus_free',  actDim = cfg.K + cfg.N + 1;
        otherwise,                  actDim = cfg.K + cfg.N;
    end
end

obsInfo = rlNumericSpec([obsDim 1]);
obsInfo.Name = 'Reward/power/geometry/CSI/gradient state';
actInfo = rlNumericSpec([actDim 1], ...
    'LowerLimit', -ones(actDim,1), 'UpperLimit', ones(actDim,1));
if waterfilling
    actInfo.Name = 'Geometry controls only (power by water-filling)';
else
    actInfo.Name = 'Power logits + geometry controls';
end

resetFcn = @() FIM_DDPG_reset(cfg);
stepFcn  = @(action, info) FIM_DDPG_step(action, info);

[testObs, ~] = resetFcn();
assert(isa(testObs,'double') && isequal(size(testObs),[obsDim 1]) && ...
    all(isfinite(testObs)), 'Reset obs must be finite double [%d 1].', obsDim);

env = rlFunctionEnv(obsInfo, actInfo, stepFcn, resetFcn);
end
