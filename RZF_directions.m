function B = RZF_directions(H,alpha)
%RZF_DIRECTIONS Column-normalized downlink RZF directions.
% H is N-by-K, with user channels as columns.
[N,K] = size(H);
assert(alpha>=0,'alpha must be nonnegative.');
% Equivalent forms: (H*H'+alpha*I)\H and H/(H'*H+alpha*I).
if N <= K
    V = (H*H' + alpha*eye(N))\H;
else
    V = H/(H'*H + alpha*eye(K));
end
nrm = vecnorm(V,2,1);
nrm(nrm<eps)=1;
B = V./nrm;
end
