function features = mcgill_compat(ref, test)
  % Call the original program with its defaults. Its two globals survive return.
  global MOVC PQopt;
  trace = evalc('PQevalAudio(ref, test);');
  limits = regexp(trace, 'PEAQ Data Boundaries: ([0-9]+) ', 'tokens', 'once');
  assert(!isempty(limits) && PQopt.DelayOverlap == 1);
  % Original PQ_Bounds with StartS = 0, Nadv = 1024 and DelayOverlap = 1.
  start_frame = floor(str2double(limits{1}) / 1024);
  info = audioinfo(ref);
  m = PQavgMOVB(MOVC, info.NumChannels, start_frame);
  adb = regexp(trace, 'ADBB:\s*(\S+)', 'tokens', 'once');
  mod = regexp(trace, 'AvgModDiff1B:\s*(\S+)', 'tokens', 'once');
  assert(strcmp(adb{1}, sprintf('%g', m(5))));
  assert(strcmp(mod{1}, sprintf('%g', m(7))));
  features = [m(5), m(7)];
  printf('RESULT %.17g %.17g\n', m(5), m(7));
endfunction
