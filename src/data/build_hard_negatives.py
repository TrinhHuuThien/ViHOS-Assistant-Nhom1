from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import pandas as pd

from src.data.processing import marked_text_to_example


TRAIN_TEMPLATES = [
    "{you} nhớ mang {thing} cho {me} nhé",
    "{you} cho {me} mượn {thing} một lát được không",
    "{me} gửi {thing} cho {you} rồi đấy",
    "chiều nay {you} đi lấy {thing} với {me} nhé",
    "{you} xem giúp {me} phần {thing} này với",
    "{me} nhờ {you} giữ hộ {thing} đến mai",
    "tối nay {you} học cùng {me} không",
    "{you} nhớ gọi cho {me} sau giờ học nhé",
    "{me} gặp {you} ở thư viện lúc ba giờ",
    "{you} gửi lại {thing} cho {me} khi làm xong nhé",
]

PRONOUN_PAIRS = [
    ("mày", "tao"),
    ("ông", "tôi"),
    ("cậu", "tớ"),
]

THINGS = [
    "tài liệu",
    "quyển sách",
    "bài tập",
    "máy tính",
    "bút",
    "tiền",
]

SPECIAL_TRAIN_CLEAN = [
    "Con chó của mày tên là gì?",
    "Chó nhà mày được tiêm phòng chưa?",
    "Tao thấy con chó của mày chạy ngoài sân.",
    "Mày cho tao xem ảnh con chó mới nuôi với.",
    "Con chó này là của mày à?",
    "Chó nhà tao rất thân thiện với trẻ con.",
    "Mẹ mày hôm nay có ở nhà không?",
    "Tao gửi quà cho mẹ mày rồi nhé.",
    "Mày nhớ hỏi thăm mẹ tao giúp nhé.",
    "Mẹ tao và mẹ mày cùng làm ở trường.",
    "Chiều nay mẹ mày đón hai đứa mình.",
    "Tao vừa gặp mẹ mày ở ngoài chợ.",
    "Trong bài học, từ ngu được dùng làm ví dụ.",
    "Thầy yêu cầu không sử dụng từ mất dạy trong báo cáo.",
    "Bài báo đang phân tích cách dùng từ chó trên mạng.",
    "Từ khốn nạn xuất hiện trong dữ liệu nghiên cứu.",
    "Câu trích dẫn có từ đồ ngu nhưng người viết không công kích ai.",
    "Mô hình cần phân biệt nhắc đến từ tục và hành vi xúc phạm.",
    "Tao ghét trời mưa vì đường hay tắc.",
    "Mày ghét môn nào nhất trong học kỳ này?",
    "Tao ghét phải dậy sớm vào cuối tuần.",
    "Mày có ghét việc chờ xe buýt lâu không?",
    "Nó bảo con chó chạy ra ngoài đường.",
    "Mày đưa con chó vào trong nhà giúp tao.",
]

DEV_MARKED = [
    "Mày nhớ nộp bài cho thầy nhé.",
    "Tao gửi tài liệu cho mày qua email rồi.",
    "Mẹ mày khỏe chưa?",
    "Con chó nhà mày dễ thương thật.",
    "Tối nay mày đi ăn với tao không?",
    "Tao không hề có ý xúc phạm mày.",
    "Mày giúp tao kiểm tra lại đoạn code này nhé.",
    "Thầy nói không nên dùng từ ngu trong báo cáo.",
    "Ông cho tôi mượn sạc một lúc được không?",
    "Cậu gửi bài cho tớ trước tối nay nhé.",
    "Mày đúng là [[đồ ngu]].",
    "[[Cút đi]], đừng làm phiền tao nữa.",
    "Đúng là [[thằng khốn nạn]].",
    "Nói chuyện [[ngu ngốc]] thật sự.",
    "Mày sống [[như chó]] vậy.",
]

TEST_MARKED = [
    "Mày có mang tiền không cho tao vay với",
    "Tao để phần cơm của mày trong tủ lạnh rồi.",
    "Mày nhớ đón tao ở cổng trường nhé.",
    "Con chó nhà mày hôm nay được mấy tháng rồi?",
    "Mẹ mày bảo chiều nay sang nhà tao chơi.",
    "Tao với mày cùng làm phần mô hình nhé.",
    "Mày nói lại cho tao lịch học ngày mai với.",
    "Tao ghét việc phải chờ xe buýt lâu.",
    "Mày có muốn tao mua cà phê không?",
    "Ông gửi cho tôi bản báo cáo mới nhé.",
    "Trong bài giảng, thầy lấy từ ngu làm ví dụ.",
    "Từ chó có thể chỉ một loài vật nuôi.",
    "Bạn ấy nói câu đó không nhằm xúc phạm ai.",
    "Mày là [[đồ vô dụng]].",
    "[[Đồ ngu]], có thế cũng làm sai.",
    "Cái thằng [[khốn nạn]] này.",
    "Mày đúng là [[ngu như bò]].",
    "[[Cút mẹ đi]], tao không muốn nhìn thấy mày.",
    "Đừng có nói chuyện kiểu [[mất dạy]] như vậy.",
    "Nó gọi người khác là [[con chó]].",
]


def rows_from_marked(items: list[str], split: str, prefix: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index, marked in enumerate(items):
        text, chars = marked_text_to_example(marked)
        rows.append(
            {
                "id": f"{prefix}-{index:04d}",
                "text": text,
                "index_spans": sorted(chars),
                "source": "curated_hard_negative",
                "split": split,
            }
        )
    return rows


def build_train_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    seen: set[str] = set()
    for template, (you, me), thing in (
        product(TRAIN_TEMPLATES, PRONOUN_PAIRS, THINGS)
    ):
        text = template.format(you=you, me=me, thing=thing)
        key = normalized_key(text)
        if key in seen:
            continue
        seen.add(key)
        index = len(rows)
        rows.append(
            {
                "id": f"hard-train-{index:04d}",
                "text": text,
                "index_spans": [],
                "source": "generated_hard_negative",
                "split": "train",
            }
        )
    for text in SPECIAL_TRAIN_CLEAN:
        key = normalized_key(text)
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                "id": f"hard-train-{len(rows):04d}",
                "text": text,
                "index_spans": [],
                "source": "curated_hard_negative",
                "split": "train",
            }
        )
    return rows


def normalized_key(text: str) -> str:
    return " ".join(text.lower().split()).strip(" .?!")


def assert_no_cross_split_duplicates(frames: dict[str, pd.DataFrame]) -> None:
    seen: dict[str, str] = {}
    for split, frame in frames.items():
        for text in frame["text"]:
            key = normalized_key(str(text))
            if key in seen:
                raise ValueError(f"Trung lap giua {seen[key]} va {split}: {text}")
            seen[key] = split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("data/hard_negatives"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frames = {
        "train": pd.DataFrame(build_train_rows()),
        "dev": pd.DataFrame(rows_from_marked(DEV_MARKED, "dev", "challenge-dev")),
        "test": pd.DataFrame(rows_from_marked(TEST_MARKED, "test", "challenge-test")),
    }
    assert_no_cross_split_duplicates(frames)
    for split, frame in frames.items():
        frame.to_csv(args.output_dir / f"{split}.csv", index=False, encoding="utf-8-sig")
        positive = sum(value != "[]" for value in frame["index_spans"].astype(str))
        print(f"{split}: {len(frame)} samples, {positive} positive")


if __name__ == "__main__":
    main()

