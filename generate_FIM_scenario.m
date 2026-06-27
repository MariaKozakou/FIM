function scenario = generate_FIM_scenario(cfg,seed)
%GENERATE_FIM_SCENARIO Generate one geometry-dependent MU-MISO scenario.

if nargin < 2 || isempty(seed)
    seed = cfg.baseSeed;
end
% RandStream requires an integer seed in [0,2^32-1].  Sanitize the
% supplied value defensively so long training runs cannot fail because of
% floating-point, negative, or oversized seeds.
maxSeed = double(intmax('uint32')); % 2^32-1
if ~isscalar(seed) || ~isfinite(seed)
    error('seed must be a finite scalar.');
end
seed = mod(floor(double(seed)),maxSeed+1);
if seed < 0
    seed = seed + maxSeed+1;
end
stream = RandStream('mt19937ar','Seed',seed);

N = cfg.N;
K = cfg.K;
L = cfg.L;
idx = (1:N).';

scenario.x_n = cfg.dx*mod(idx-1,cfg.Nx);
scenario.z_n = cfg.dz*floor((idx-1)/cfg.Nx);

% Path angles. This follows the angle range used by the supplied FIM code.
scenario.theta = rand(stream,L,1)*2*pi/3 + pi/6;
scenario.phi   = rand(stream,L,1)*2*pi/3 + pi/6;

% Users are uniform over the area of an annulus.
userAngle = 2*pi*rand(stream,K,1);
u = rand(stream,K,1);
horizontalDistance = sqrt(cfg.Rmin^2 + u.*(cfg.Rmax^2-cfg.Rmin^2));

scenario.location_x = horizontalDistance.*cos(userAngle);
scenario.location_y = horizontalDistance.*sin(userAngle);
scenario.location_z = cfg.H_UE*ones(K,1);
scenario.horizontalDistance = horizontalDistance;
scenario.distance = sqrt(horizontalDistance.^2 + (cfg.H_BS-cfg.H_UE)^2);

pathLossPerPath = cfg.C0*scenario.distance.^(-cfg.pathLossExponent)/L;
smallScale = sqrt(1/2)*(randn(stream,L,K)+1i*randn(stream,L,K));
scenario.coe_true = smallScale*diag(sqrt(pathLossPerPath));
scenario.pathLossPerPath = pathLossPerPath;
scenario.seed = seed;
end
