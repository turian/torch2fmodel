function observe(frame, relative, channel, Es, Ehs, incoming, outgoing, pattern, precursors)
  % The original driver still runs the entire fixture, including the EOF frame.
  if frame > 24
    return;
  endif
  if frame == 1 && channel == 0
    if !isequal(Es(1,:), Es(2,:)) || isequal(outgoing.Eavg(1,:), outgoing.Eavg(2,:))
      error('The retained-frame witness lost its equal input and differing modulation history');
    endif
  endif
  global oracle_channel_rows;
  oracle_channel_rows(end+1,:) = [frame, relative, channel, precursors.Mt1B, precursors.Wt];
  nc = columns(Es);
  fid = fopen(fullfile(getenv('MODULATION_DIR'), 'bands.tsv'), 'at');
  if fid < 0
    error('Cannot open modulation band trace');
  endif
  for s = 1:rows(Es)
    values = [0:nc-1; Es(s,:); Ehs(s,:); incoming.Ese(s,:); incoming.DE(s,:);
              incoming.Eavg(s,:); outgoing.Ese(s,:); outgoing.DE(s,:);
              outgoing.Eavg(s,:); pattern(s,:)];
    prefix = sprintf('%d\t%d\t%d\t%d\t', frame, relative, channel, s-1);
    fprintf(fid, [prefix, '%d', repmat('\t%.17g', 1, 9), '\n'], values);
  endfor
  fclose(fid);
endfunction
