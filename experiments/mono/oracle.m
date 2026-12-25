% Inspect the original file interface and observe the copied driver at its call sites.
addpath(genpath(pwd));
global MOVC;
ref = getenv('MONO_REF');
test = getenv('MONO_TEST');
mode = getenv('MONO_MODE');
paths = {ref, test};
for j = 1:2
  [sz, fs, bits] = wavread(paths{j}, 'size');
  y = wavread(paths{j}, [1 sz(1)]);
  assert(isequal(size(y), sz) && fs == 48000 && bits == 16);
  par = PQwavFilePar(paths{j});
  result.decoder(j,:) = [sz, par.Nframe, par.Nchan];
  % audioread yields [time, channel]. Flatten the transpose for interleaved PCM.
  counts = int16((32768 * y).');
  result.pcm{j} = hash('sha256', char(typecast(counts(:), 'uint8')(:).'));
endfor

if strcmp(mode, 'baseline')
  % This adapter runs pristine PQevalAudio, re-averages its original MOVC in
  % full precision and checks both against the original printed values.
  printed = evalc('original = mcgill_compat(ref, test);');
  result.pristine_words = cellstr(num2hex(original(:)));
endif
printed = evalc('[mov,warm,grid,reads,states,stored] = PQtraceAudio(ref,test);');
result.words = cellstr(num2hex([mov(5); mov(7)]));
bounds = regexp(printed, 'PEAQ Data Boundaries: (\d+) \([^)]+\) - (\d+) ', 'tokens', 'once');
assert(numel(bounds) == 2);
result.bounds = str2double(bounds);
result.reads = reads;
result.stored = stored;
result.warmup = warm;
result.octave = version();
result.mt = MOVC.MDiff.Mt1B;
result.wt = MOVC.MDiff.Wt;
result.pc = MOVC.PD.Pc;
result.qc = MOVC.PD.Qc;

if strcmp(mode, 'omit-last')
  for field = fieldnames(MOVC)'
    for sub = fieldnames(MOVC.(field{1}))'
      v = MOVC.(field{1}).(sub{1});
      assert(columns(v) == length(stored));
      MOVC.(field{1}).(sub{1}) = v(:,1:end-1);
    endfor
  endfor
  changed = PQavgMOVB(MOVC, rows(result.mt), warm);
  result.omitted_words = cellstr(num2hex([changed(5); changed(7)]));
endif
printf('MONO_TRACE %s\n', jsonencode(result));
