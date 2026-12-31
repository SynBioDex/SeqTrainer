import pandas as pd

from seqtrainer.pwm import main


def test_pwm_cli_annotates_both_splits(tmp_path):
    train = tmp_path / "train.tsv"
    test = tmp_path / "test.tsv"
    output = tmp_path / "out.csv"
    train.write_text("TTGACAGGGGGGGGGGGGGGGGGTATAAT\t1.0\n")
    test.write_text("GGGGGGTATAATGG\t2.0\n")

    main([str(train), str(test), "--output", str(output)])

    result = pd.read_csv(output)
    assert result["dataset"].tolist() == ["train", "test"]
    assert result["minus10"].tolist() == ["TATAAT", "TATAAT"]
    assert result.loc[0, "minus35"] == "TTGACA"
