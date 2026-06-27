function [Rsum,sinr,rates] = sum_rate(H,B,p,sigma2)
%SUM_RATE Evaluate equations (38)-(40).
G=abs(H'*B).^2;
p=p(:);
received=G*p;
desired=diag(G).*p;
interference=received-desired;
sinr=desired./(interference+sigma2);
rates=log2(1+sinr);
Rsum=sum(rates);
end
