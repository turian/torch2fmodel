% Inspect the generated observer copy of the SHA-256-pinned original driver.
addpath(genpath(pwd));
global MOVC;
ref = getenv('TRACE_REFERENCE');
test = getenv('TRACE_TEST');
mode = getenv('TRACE_MODE');

if strcmp(mode, 'anchor')
  original = evalc('mcgill_compat(ref, test);');
  pair = regexp(original, 'RESULT (\S+) (\S+)', 'tokens', 'once');
  assert(numel(pair) == 2);
  before = str2double(pair);
endif

printed = evalc('[mov, warm, grid, reads] = PQtraceAudio(ref, test);');
lim = regexp(printed, 'PEAQ Data Boundaries: (\d+) \([^)]+\) - (\d+) ', 'tokens', 'once');
assert(numel(lim) == 2);
result.bounds = str2double(lim);
result.driver_frame_limits = grid;
if !strcmp(mode, 'bounds')
  result.adb = mov(5);
  result.avg_mod_diff1 = mov(7);
  assert(all(isfinite([result.adb result.avg_mod_diff1])));
  if strcmp(mode, 'anchor')
    assert(isequal(before, [result.adb, result.avg_mod_diff1]));
  endif
  result.averager_warmup_argument = warm;
  result.driver_reads = reads; % [reference sample, test sample, retained-relative frame]
  result.modulation = MOVC.MDiff.Mt1B;
  result.weights = MOVC.MDiff.Wt;
  result.pc = MOVC.PD.Pc;
  result.qc = MOVC.PD.Qc;
  assert(rows(MOVC.MDiff.Mt1B) == 2 && columns(MOVC.MDiff.Mt1B) == numel(result.pc));
  assert(numel(result.pc) == sum(reads(:,3) >= 0));
endif
if strcmp(mode, 'anchor')
  result.uninstrumented = before;
endif
printf('TRACE_RESULT %s\n', jsonencode(result));
