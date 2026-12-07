# FolioLamp · 폴리오램프

FolioLamp는 질문에 답하기 전, 읽을 수 있는 로컬 자료에서 관련 출처를 먼저 찾아 줍니다. 책의 필요한 대목을 비추는 독서등에서 이름을 따왔습니다. 모델이나 외부 서비스 없이 실행합니다.

```sh
python3 -B foliolamp.py examples/sample.json "blue orchard"
python3 -B -m unittest discover -s tests -v
```

프로젝트 사본에서 설치할 때는 `python3 -m pip install .`을 실행합니다. 표준 라이브러리만 사용하며, 패키지 빌드에는 setuptools가 필요합니다. 위 예제는 설치 없이도 실행할 수 있습니다.

자료 파일의 `allowed_ids`와 `documents`는 같은 파일을 관리하는 호출자가 지정합니다. 여러 사용자 사이에 접근 정책을 강제해야 한다면 사용자가 고칠 수 없는 별도 경계에서 입력 범위를 결정해야 합니다. 검색 결과는 ID와 출처만 담습니다. 예제의 자료는 모두 합성입니다.

## 질문 훅과 대체 스킬

[읽기 전용 어댑터 규격](docs/read-adapter.md)에 질문과 출처의 반환 형식을 설명했습니다. 패키지를 설치한 환경에서 소스 폴더의 합성 이벤트 세 건을 실행합니다.

```sh
python examples/question_hook.py examples/sample.json < examples/question-events.jsonl
```

첫 질문에 출처 한 건이 반환되고, 같은 턴의 재시도와 관련 없는 질문에는 출처 없이 계속 응답합니다. 훅을 지원하지 않는 호스트의 [대체 스킬](skills/foliolamp-recall/SKILL.md)은 설치된 어댑터를 직접 호출합니다.

```sh
python -I -m foliolamp_adapter examples/sample.json -- "blue orchard"
```
