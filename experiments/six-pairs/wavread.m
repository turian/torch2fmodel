function [y, fs, bits] = wavread(filename, selection)
  % Only the two historical wavread calls made by PQevalAudio v1r0.
  if ischar(selection) && strcmp(selection, 'size')
    info = audioinfo(filename);
    y = [info.TotalSamples, info.NumChannels];
    fs = info.SampleRate;
    bits = info.BitsPerSample;
    assert(bits == 16);
  else
    assert(isnumeric(selection) && numel(selection) == 2 && nargout == 1);
    y = audioread(filename, selection);
  endif
endfunction
