
#[cfg(test)]
mod maintenance_cases {
    use super::*;

    #[test]
    fn range_witnesses() {
        let ch = [0, 0, 0, 0, 0, 201];
        let answer = mcgill_channel_start(&ch, 1, 6);
        let strict = std::env::var_os("STRICT_MUTANT").is_some();
        eprintln!("signed=[0,0,0,0,0,201] begin=1 end=6 result={answer:?} strict={strict}");
        assert_eq!(answer, if strict { None } else { Some(1) });
        assert_eq!(mcgill_channel_start(&[0; 6], 1, 6), None);
        assert_eq!(mcgill_channel_start(&ch, 0, 6), if strict { None } else { Some(1) });
        assert_eq!(mcgill_channel_start(&[201, 0, 0, 0, 0, 0], 0, 6), Some(0));
        assert!(mcgill_start(&ch, &ch).is_ok());
    }
}
