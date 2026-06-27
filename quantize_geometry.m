function y_q = quantize_geometry(y, Q, zeta)
%QUANTIZE_GEOMETRY  Project geometry to nearest discrete level.
%
% Each element y_n is rounded to the nearest value in
%   {0, zeta/(Q-1), 2*zeta/(Q-1), ..., zeta}
%
% Inputs:
%   y     - N x 1 continuous geometry
%   Q     - number of quantization levels (e.g. 2, 4, 8, 16)
%   zeta  - maximum geometry displacement
%
% Output:
%   y_q   - N x 1 quantized geometry

levels = linspace(0, zeta, Q);   % Q discrete levels
y     = min(max(y(:), 0), zeta);

% For each element, find nearest level.
y_q = zeros(size(y));
for n = 1:numel(y)
    [~, idx] = min(abs(y(n) - levels));
    y_q(n)   = levels(idx);
end
end
