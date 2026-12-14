function digest = PQtraceState(memory)
  % PQinitFMem's complete state, in a fixed channel/field order.
  values = [];
  for channel = 1:numel(memory)
    m = memory(channel);
    values = [values; m.TDS.Ef(:); m.Adap.P(:); m.Adap.Rn(:); m.Adap.Rd(:);
              m.Adap.PC(:); m.Env.Ese(:); m.Env.DE(:); m.Env.Eavg(:)];
  endfor
  digest = hash('sha256', reshape(num2hex(values).', 1, []));
endfunction
