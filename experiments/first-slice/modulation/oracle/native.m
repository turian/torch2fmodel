global MOVC oracle_channel_rows oracle_clock;
features = mcgill_compat(getenv('MODULATION_REF'), getenv('MODULATION_TEST'));
printf('FEATURE_BITS %s %s\n', num2hex(features(1)), num2hex(features(2)));
baseline = fullfile(getenv('MODULATION_DIR'), 'original.mat');
if strcmp(getenv('MODULATION_MODE'), 'pristine')
  save('-mat7-binary', baseline, 'MOVC');
  return;
endif

original = load(baseline);
if !isequaln(original.MOVC, MOVC)
  error('The observers changed the native MOV precursor arrays');
endif
% The driver and the compatibility adapter both call PQavgMOVB.
if !isequal(oracle_clock, [1,23; 1,23])
  error('Unexpected warmup argument or number of skipped retained frames');
endif
fid = fopen(fullfile(getenv('MODULATION_DIR'), 'rows.tsv'), 'at');
if fid < 0
  error('Cannot open modulation precursor trace');
endif
for k = 1:rows(oracle_channel_rows)
  row = oracle_channel_rows(k,:);
  if row(2) >= 0
    c = row(3)+1;
    t = row(2)+1;
    if !isequal(row(4:5), [MOVC.MDiff.Mt1B(c,t), MOVC.MDiff.Wt(c,t)])
      error('Observed immediate modulation output differs from stored precursor');
    endif
  endif
  fprintf(fid, '%d\t%d\t%d\t%.17g\t%.17g\n', row);
endfor
fclose(fid);
printf('MODULATION_CLOCK %d %d\n', oracle_clock(1,:));
