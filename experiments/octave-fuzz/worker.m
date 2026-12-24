% Zero-logic persistent GNU Octave worker for pinned McGill PQevalAudio Basic v1r0.
%
% IPC contract (line-oriented tab-delimited text over stdin/stdout):
%   Startup: READY\t<octave_version>\t<fftw_threads>\t<fftw_planner>
%   Request: PING\t<req_id>
%   Reply:   PONG\t<req_id>
%   Request: EVAL\t<req_id>\t<ref_wav>\t<test_wav>
%   Reply:   OK\t<req_id>\t<adb_hex16>\t<mod_hex16>
%        or  ERR\t<req_id>\t<err_id>\t<single_line_message>
%   Request: QUIT\t<req_id>
%   Reply:   BYE\t<req_id>
%
% Guardrails:
%   - Uses input('', 's') + page_screen_output(0) + more off (avoids fgetl/fgets
%     non-TTY pipe hangs observed on GNU Octave 8.4.0).
%   - Promotes only empirically proven Octave 8.4.0 warnings to errors
%     (Octave:neg-dim-as-zero).
%   - Contains no scoring formulas, tolerances, or candidate expectations.

page_screen_output(0);
more off;
% Pin FFTW threads and planner explicitly so direct invocations match single-thread
% OMP_NUM_THREADS=1 runs at 0 ULP. GNU Octave 8.4.0 otherwise defaults fftw('threads')
% to the smaller of 3 and OMP_NUM_THREADS (or the available processors when unset), and
% the thread count shifts 2048-point FFT rounding; see verify2fmodel#268.
fftw('threads', 1);
fftw('planner', 'estimate');
% Append McGill subdirectories behind --path <shims> so shims take precedence.
addpath(genpath(pwd), '-end');

% Promoted warning IDs empirically verified to fire as warnings on GNU Octave 8.4.0.
warning('error', 'Octave:neg-dim-as-zero');

function s = sanitize_field(text)
  if isempty(text)
    s = '';
    return;
  endif
  s = strrep(text, "\r", ' ');
  s = strrep(s, "\n", ' ');
  s = strrep(s, "\t", ' ');
  s = strtrim(s);
endfunction

function [adb_hex, mod_hex] = eval_mcgill_pair(ref_wav, test_wav)
  global MOVC PQopt;
  trace = evalc('PQevalAudio(ref_wav, test_wav);');
  limits = regexp(trace, 'PEAQ Data Boundaries: ([0-9]+) ', 'tokens', 'once');
  assert(~isempty(limits) && PQopt.DelayOverlap == 1, ...
         'worker:missing-bounds', 'Missing PEAQ Data Boundaries or unexpected DelayOverlap');
  start_frame = floor(str2double(limits{1}) / 1024);
  info = audioinfo(ref_wav);
  m = PQavgMOVB(MOVC, info.NumChannels, start_frame);
  adb_tok = regexp(trace, 'ADBB:\s*(\S+)', 'tokens', 'once');
  mod_tok = regexp(trace, 'AvgModDiff1B:\s*(\S+)', 'tokens', 'once');
  assert(~isempty(adb_tok) && ~isempty(mod_tok), ...
         'worker:missing-mov', 'Missing ADBB or AvgModDiff1B in PQevalAudio output');
  assert(strcmp(adb_tok{1}, sprintf('%g', m(5))), ...
         'worker:adb-mismatch', 'Re-averaged ADBB disagreed with printed PQevalAudio value');
  assert(strcmp(mod_tok{1}, sprintf('%g', m(7))), ...
         'worker:mod-mismatch', 'Re-averaged AvgModDiff1B disagreed with printed PQevalAudio value');
  adb_hex = tolower(num2hex(double(m(5))));
  mod_hex = tolower(num2hex(double(m(7))));
  assert(ischar(adb_hex) && numel(adb_hex) == 16 && ischar(mod_hex) && numel(mod_hex) == 16, ...
         'worker:hex-format', 'Expected 16-char IEEE-754 binary64 hex words');
endfunction

printf('READY\t%s\t%d\t%s\n', OCTAVE_VERSION, fftw('threads'), fftw('planner'));
fflush(stdout);

while true
  try
    line = input('', 's');
  catch
    break;
  end_try_catch

  if isempty(line) && feof(stdin)
    break;
  endif

  line = strrep(line, "\r", '');
  if isempty(line)
    continue;
  endif

  parts = strsplit(line, "\t", 'CollapseDelimiters', false);
  cmd = parts{1};
  req_id = '';
  if numel(parts) >= 2
    req_id = parts{2};
  endif

  if strcmp(cmd, 'QUIT')
    printf('BYE\t%s\n', sanitize_field(req_id));
    fflush(stdout);
    break;
  elseif strcmp(cmd, 'PING')
    printf('PONG\t%s\n', sanitize_field(req_id));
    fflush(stdout);
  elseif strcmp(cmd, 'EVAL')
    if numel(parts) ~= 4 || isempty(req_id) || isempty(parts{3}) || isempty(parts{4})
      printf('ERR\t%s\tprotocol:bad-eval\tExpected EVAL with req_id, ref_wav, and test_wav\n', ...
             sanitize_field(req_id));
      fflush(stdout);
      continue;
    endif
    try
      [adb_hex, mod_hex] = eval_mcgill_pair(parts{3}, parts{4});
      printf('OK\t%s\t%s\t%s\n', sanitize_field(req_id), adb_hex, mod_hex);
    catch err
      err_id = sanitize_field(err.identifier);
      if isempty(err_id)
        err_id = 'octave:error';
      endif
      err_msg = sanitize_field(err.message);
      printf('ERR\t%s\t%s\t%s\n', sanitize_field(req_id), err_id, err_msg);
    end_try_catch
    fflush(stdout);
  else
    printf('ERR\t%s\tprotocol:unknown-command\t%s\n', ...
           sanitize_field(req_id), sanitize_field(cmd));
    fflush(stdout);
  endif
endwhile
