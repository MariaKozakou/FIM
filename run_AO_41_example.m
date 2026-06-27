clc;
clearvars;
clear functions;
close all;

% Pure sum-rate AO example for problem (41).
% Zero user powers are allowed by design.

L = 4;
K = 4;
Nx = 2;
Nz = 2;
N = Nx*Nz;

sigma2 = 10^(-9.4);
Pt_dBm = 10;
Pt = 10^((Pt_dBm-30)/10);
zeta = 0.5;
C0 = 10^(-61.38/10);

idx = (1:N).';
x_n = 0.5*mod(idx-1,Nx);
z_n = 0.5*floor((idx-1)/Nx);

rng(42);
theta = rand(L,1)*2*pi/3+pi/6;
phi = rand(L,1)*2*pi/3+pi/6;
angle = rand(K,1)*2*pi;
radius = rand(K,1);
location_x = sin(angle).*radius*10;
location_y = cos(angle).*radius*10+20;
location_z = -5;
distance = sqrt(location_x.^2+location_y.^2+location_z.^2);
pathLoss = C0*distance.^(-2.2)/L;
smallScale = sqrt(1/2)*(randn(L,K)+1i*randn(L,K));
coe_true = smallScale*diag(sqrt(pathLoss));

opts.maxAO = 300;
opts.maxPowerIter = 500;
opts.tolAO = 1e-7;
opts.powerPGTol = 1e-8;
opts.geometryPGTol = 1e-5;
opts.initialPowerStep = 1;
opts.initialGeometryStep = 1;
opts.minLineSearchStep = 1e-10;
opts.backtrack = 0.5;
opts.armijo = 1e-4;
opts.geometryTol = 1e-12;
opts.fdStep = 1e-3*zeta;
opts.y0 = rand(N,1)*zeta;
opts.p0 = (Pt/K)*ones(K,1);
opts.verbose = true;

result = AO_FIM_sumrate(x_n,z_n,theta,phi,coe_true, ...
    Pt,sigma2,zeta,opts);

fprintf('\n============================================================\n');
fprintf('PURE SUM-RATE AO TERMINATION SUMMARY\n');
fprintf('============================================================\n');
fprintf('Converged              : %s\n',mat2str(result.converged));
fprintf('AO iterations          : %d\n',result.iterations);
fprintf('Stopping reason        : %s\n',result.stopReason);
fprintf('Final sum rate         : %.8f bit/s/Hz\n',result.sumRate);
fprintf('Total allocated power  : %.6e W\n',sum(result.p));
fprintf('Power budget           : %.6e W\n',Pt);
fprintf('Power-budget error     : %.3e W\n',abs(sum(result.p)-Pt));
fprintf('Active users           : %d of %d\n',nnz(result.p > 1e-10*max(Pt,1)),K);

fprintf('\nFinal powers p_k [W]:\n');
disp(result.p.');
fprintf('Final SINRs (linear):\n');
disp(result.sinr.');
fprintf('Final SINRs [dB]:\n');
disp((10*log10(max(result.sinr,realmin))).');
fprintf('Final user rates [bit/s/Hz]:\n');
disp(result.rates.');
fprintf('Final FIM displacements y_n/lambda:\n');
disp(result.y.');

figure;
plot(0:numel(result.history.sumRate)-1,result.history.sumRate,'o-','LineWidth',1.2);
xlabel('AO iteration'); ylabel('Sum spectral efficiency [bit/s/Hz]'); grid on;

figure;
plot(0:size(result.history.y,2)-1,result.history.y.','LineWidth',1.1);
xlabel('AO iteration'); ylabel('Element displacement y_n / \lambda'); grid on;
legend(compose('Element %d',1:N),'Location','best');

figure;
semilogy(1:numel(result.history.geometryPGNorm), ...
    max(result.history.geometryPGNorm,realmin),'o-','LineWidth',1.2);
xlabel('AO iteration'); ylabel('Geometry projected-gradient norm'); grid on;

figure;
semilogy(1:numel(result.history.powerPGNorm), ...
    max(result.history.powerPGNorm,realmin),'o-','LineWidth',1.2);
xlabel('AO iteration'); ylabel('Power projected-gradient norm'); grid on;

figure;
semilogy(1:numel(result.history.geometryStep), ...
    max(result.history.geometryStep,realmin),'o-','LineWidth',1.2);
xlabel('AO iteration'); ylabel('Accepted geometry step'); grid on;

figure;
bar(1:K,result.p);
xlabel('User index'); ylabel('Allocated power [W]'); grid on;
