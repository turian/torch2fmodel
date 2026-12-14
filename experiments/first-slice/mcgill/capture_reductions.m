function complete = capture_reductions(path, movc, stored, reads, warm, ref, test, mode)
  % Preserve the exact binary64 operands passed to the historical time reducer.
  values = [movc.MDiff.Mt1B; movc.MDiff.Wt; movc.PD.Pc; movc.PD.Qc];
  assert(rows(values) == 6 && columns(values) == numel(stored));
  fid = fopen(path, 'w');
  assert(fid >= 0);
  unwind_protect
    for i = 1:numel(stored)
      words = cellstr(num2hex(values(:,i)));
      fprintf(fid, '%d\t%s\t%s\t%s\t%s\t%s\t%s\n', stored(i), words{:});
    endfor
  unwind_protect_cleanup
    fclose(fid);
  end_unwind_protect

  complete = struct();
  if !strcmp(mode, 'anchor')
    return;
  endif
  retained = reads(reads(:,3) >= 0, :);
  assert(isequal(retained(:,3)', 0:numel(stored)-1));
  assert(isequal(retained(:,1)', stored * 1024));
  sizes = [audioinfo(ref).TotalSamples, audioinfo(test).TotalSamples];
  padding = max(0, retained(:,1:2) + 2048 - sizes);
  keep = all(padding == 0, 2);
  assert(all(keep(1:end-1)));  % On this corpus only the final read can extend beyond EOF.
  % Filter history and the absolute eligibility clock are identical. Change only
  % the retained columns passed to the pinned native reducer, for every MOV.
  for field = fieldnames(movc)'
    name = field{1};
    for child = fieldnames(movc.(name))'
      key = child{1};
      assert(columns(movc.(name).(key)) == numel(keep));
      movc.(name).(key) = movc.(name).(key)(:, keep);
    endfor
  endfor
  final = PQavgMOVB(movc, 2, warm);
  complete.feature_bits = cellstr(num2hex([final(5); final(7)]));
  complete.final_padding = padding(end,:);
  complete.length = sizes;
  complete.frames = stored(keep);
endfunction
