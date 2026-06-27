function [H,B,alpha] = FIM_channel_and_RZF(y,scenario,cfg)
%FIM_CHANNEL_AND_RZF Reconstruct channel and normalized RZF directions.

if isempty(cfg.rzfAlpha)
    alpha = cfg.K*cfg.sigma2/max(cfg.Pt,eps);
else
    alpha = cfg.rzfAlpha;
end
H = Y2channel(scenario.x_n,y,scenario.z_n,scenario.theta, ...
    scenario.phi,scenario.coe_true);
B = RZF_directions(H,alpha);
end
