% Probe inside the original PQ_excitCB, immediately after the second PQSpreadCB.
global capture_start capture_channel;
if capture_channel == 0 && (capture_start == 0 || capture_start == 1024)
    fid = fopen(getenv('EXCITATION_ROWS'), 'at');
    assert(fid >= 0);
    for s = 1:2
        fields = {X2(s,:), W2, Xw2(s,:), Eb(s,:), E(s,:), Es(s,:)};
        for k = 1:length(fields)
            fprintf(fid, '%d %d %d', capture_start, s-1, k);
            fprintf(fid, ' %.17g', fields{k});
            fprintf(fid, '\n');
        end
    end
    fclose(fid);
end
