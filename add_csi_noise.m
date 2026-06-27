function [H_hat, sigma_e] = add_csi_noise(H_true, rho_e, rng_seed)
%ADD_CSI_NOISE  Add MMSE-type CSI estimation error to channel matrix.
%
% Model: H_hat = H_true + E
%        E ~ CN(0, sigma_e^2 * I_{N x K})
%        sigma_e^2 = rho_e * ||H_true||_F^2 / (N*K)
%
% rho_e = 0:    perfect CSI (H_hat = H_true)
% rho_e = 0.01: 1% normalized error variance (mild imperfection)
% rho_e = 0.1:  10% normalized error variance (moderate)
% rho_e = 0.5:  50% normalized error variance (severe)
%
% The noise variance is normalized by ||H_true||_F^2/(N*K) so that
% rho_e is the signal-to-noise ratio of the channel estimate,
% independent of the channel magnitude.
%
% Inputs:
%   H_true   - N x K true channel matrix (complex)
%   rho_e    - normalized CSI error variance (scalar >= 0)
%   rng_seed - optional random seed for reproducibility
%
% Outputs:
%   H_hat    - N x K noisy channel estimate
%   sigma_e  - actual noise standard deviation used

if nargin >= 3 && ~isempty(rng_seed)
    rng(rng_seed);
end

if rho_e <= 0
    H_hat   = H_true;
    sigma_e = 0;
    return;
end

[N, K] = size(H_true);
hNorm2 = norm(H_true, 'fro')^2;

% Noise variance normalized to channel power.
sigma_e2 = rho_e * hNorm2 / (N * K);
sigma_e  = sqrt(sigma_e2);

% Complex Gaussian noise: real + imag each ~ N(0, sigma_e^2/2).
noise  = (sigma_e / sqrt(2)) * (randn(N, K) + 1j * randn(N, K));
H_hat  = H_true + noise;
end
