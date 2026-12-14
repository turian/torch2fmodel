% All detector and pooling values are computed by McGill's actual routines.
tmp = getenv('DET_TMP');
global MOVC det_file det_name det_active det_frame det_channel det_template;
det_name = 'wave';
det_active = false;
if strcmp(getenv('DET_MODE'), 'observed')
    det_file = fopen(fullfile(tmp, 'detection.tsv'), 'wt');
    assert(det_file >= 0);
end
ref = fullfile(tmp, 'ref.wav');
test = fullfile(tmp, 'test.wav');
features = mcgill_compat(ref, test);
snapshot = fullfile(tmp, 'pristine.mat');
if strcmp(getenv('DET_MODE'), 'pristine')
    save('-mat7-binary', snapshot, 'MOVC', 'features');
    return;
end
plain = load(snapshot);
assert(isequaln(plain.MOVC, MOVC));
assert(isequal(num2hex(features(:)), num2hex(plain.features(:))));
fprintf(det_file, 'F %s %s\n', num2hex(features(1)), num2hex(features(2)));

% Supply the direct stereo witness to the very same PQmovPD and PQframeMOV.
% The unobserved MOVI fields are from an actual retained frame.
det_frame = 0;
det_active = true;
names = {'direct', 'louder'};
levels = {[59.25, 60; 7.5, 10], [21.5, 20; -18.5, -20]};
for j = 1:length(names)
    det_name = names{j};
    degrees = levels{j};
    for ch = 1:2
        det_channel = ch - 1;
        ehs = ones(2, 109);
        ehs(:, 1) = 10 .^ (degrees(ch, :)' / 10);
        det_template(ch).PD = PQmovPD(ehs);
    end
    PQframeMOV(0, det_template);
    fprintf(det_file, 'P %s 0 %s %s\n', det_name, num2hex(MOVC.PD.Pc(1)), num2hex(MOVC.PD.Qc(1)));
end

% Inject probabilities at the pooling boundary, independent of Ehs reachability.
for k = 1:3
    second = [0, 2^(-53), 2^(-52)];
    for ch = 1:2
        det_template(ch).PD.p = zeros(1, 109);
        det_template(ch).PD.q = zeros(1, 109);
    end
    det_template(1).PD.p(1:2) = [0.5, second(k)];
    det_template(2).PD.q(2) = 1;
    PQframeMOV(0, det_template);
    fprintf(det_file, 'T %d %s %s %s\n', k-1, num2hex(second(k)), ...
            num2hex(MOVC.PD.Pc(1)), num2hex(MOVC.PD.Qc(1)));
end
assert(fclose(det_file) == 0);
