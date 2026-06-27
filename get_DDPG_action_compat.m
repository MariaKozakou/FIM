function action = get_DDPG_action_compat(agent, obs)
%GET_DDPG_ACTION_COMPAT  Deterministic action from DDPG or TD3 agent.
% Works with rlDDPGAgent, rlTD3Agent, and saved agent structs.
% Noise is NOT applied (deterministic evaluation).
try
    a = getAction(agent, {obs});
    if iscell(a), a = a{1}; end
catch
    a = getAction(agent, obs);
    if iscell(a), a = a{1}; end
end
action = double(a(:));
end
