% Inspect the generated observer copy of the SHA-256-pinned original driver.
addpath(genpath(pwd));
global MOVC;
ref = getenv('TRACE_REFERENCE');
test = getenv('TRACE_TEST');
mode = getenv('TRACE_MODE');

if strcmp(mode, 'original')
  printed = evalc('before = mcgill_compat(ref, test);');
  result.feature_bits = cellstr(num2hex(before(:)));
  printf('TRACE_RESULT %s\n', jsonencode(result));
  return;
endif

printed = evalc('[mov, warm, grid, reads, stateHashes, stored] = PQtraceAudio(ref, test);');
lim = regexp(printed, 'PEAQ Data Boundaries: (\d+) \([^)]+\) - (\d+) ', 'tokens', 'once');
assert(numel(lim) == 2);
result.bounds = str2double(lim);
result.driver_frame_limits = grid;
if strcmp(mode, 'anchor')
  result.stored_frames = stored;
endif
if !strcmp(mode, 'bounds')
  if !isempty(getenv('TRACE_OPERANDS'))
    result.complete = capture_reductions(getenv('TRACE_OPERANDS'), MOVC, stored, reads, warm, ref, test, mode);
  endif
  result.adb = mov(5);
  result.avg_mod_diff1 = mov(7);
  assert(all(isfinite([result.adb result.avg_mod_diff1])));
  result.feature_bits = cellstr(num2hex([result.adb; result.avg_mod_diff1]));
  result.averager_warmup_argument = warm;
  result.driver_reads = reads; % [reference sample, test sample, retained-relative frame]
  result.modulation = MOVC.MDiff.Mt1B;
  result.weights = MOVC.MDiff.Wt;
  result.filter_history_sha256 = hash('sha256', [stateHashes{:}]);
  firstShared = floor(result.bounds(1) / 1024) - grid(1) + 1;
  shared = [MOVC.MDiff.Mt1B(:,firstShared:end); MOVC.MDiff.Wt(:,firstShared:end);
            MOVC.PD.Pc(:,firstShared:end); MOVC.PD.Qc(:,firstShared:end)];
  result.shared_precursors_sha256 = hash('sha256', reshape(num2hex(shared(:)).', 1, []));
  result.pc = MOVC.PD.Pc;
  result.qc = MOVC.PD.Qc;
  assert(rows(MOVC.MDiff.Mt1B) == 2 && columns(MOVC.MDiff.Mt1B) == numel(result.pc));
  assert(numel(result.pc) == sum(reads(:,3) >= 0));
endif
printf('TRACE_RESULT %s\n', jsonencode(result));
