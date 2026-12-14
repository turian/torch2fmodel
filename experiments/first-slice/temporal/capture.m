global MOVC;
text = evalc("mcgill_compat(getenv('TEMPORAL_REF'), getenv('TEMPORAL_TEST'));");
printf('%s', text);
% mcgill_compat captures driver stdout itself; redirect hooks directly to a
% trace file so they survive nested evalc.
path = getenv('TEMPORAL_MOVS');
if exist(path, 'file')
    original = load(path);
    assert(isequaln(original.MOVC, MOVC));
else
    save('-mat7-binary', path, 'MOVC');
end
