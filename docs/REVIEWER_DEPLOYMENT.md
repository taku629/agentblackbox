# レビュー用デモの動かし方と公開状況

更新: 2026年12月19日（日本時間）。本番設定を変更せずに確認した結果です。

## 採用担当者向け：GitHubの記録済みデモを使う

[日本語README](../README.ja.md) のPNGとGIFは、合成入力から実際に記録・再生した出力です。閲覧時に外部API、アカウント、SQLiteサーバーは不要です。リポジトリのサンプルを動かす場合は、[READMEの手順](../README.ja.md#手元でそのまま実行)を使います。PR未マージ時は新しいサンプルが入った専用ブランチを取得してください。

## PyPIとソースの違い

| 確認項目 | PyPIの `0.2.0` | リポジトリの `0.2.2` |
| --- | --- | --- |
| SQLite記録、一覧、CLI再生、JSON出力 | Python 3.12の新規仮想環境で確認 | ソースのテストで確認 |
| Pythonでの再生・出力 | セッションインスタンスの `bb.replay()`、`bb.export_json()` | `BlackBox.replay(id)`、`BlackBox.export_json(id)` |
| `MockBlackBox`、認証情報マスク、共有リンク | 同梱なし | 現在のソースに含む。マスクは既知パターンのみ |
| ダッシュボード | 合成データで一覧／詳細／JSON出力／分析の4経路をテスト | 合成データで同じ4経路をテスト。公開稼働とは別 |
| ダッシュボードの初期バインド | 全インターフェース | ループバック |

PyPI版でパッケージだけを試す場合:

```bash
python -m pip install 'agentblackbox==0.2.0'
python -m pip show agentblackbox
agentblackbox sessions
```

PyPI版のダッシュボードが必要な場合は、テスト用のローカル環境でこちらを実行します。APIキーは受信するイベント書き込みの保護用であり、ダッシュボード閲覧全体を保護するものではありません。実データ入りのダッシュボードを公開しないでください。

```bash
python -m pip install 'agentblackbox[dashboard]==0.2.0'
agentblackbox dashboard --host 127.0.0.1 --port 8765
```

## ホスト型デモの公開状況

- GitHub Pagesの旧URLは404。公開リポジトリの[メタデータ](https://api.github.com/repos/taku629/agentblackbox)は `has_pages: false` で、過去の[Pagesデプロイ記録](https://api.github.com/repos/taku629/agentblackbox/deployments)はあります。現在の公開は確認できません。
- 共有ビューア用のカスタムドメインはブラウザで接続時にエラー。DNS、ドメイン所有、ホスティング側の紐付けは管理画面での確認が必要です。ページ到達性を前提とする案内には使いません。
- 追加で公開する場合は、**録画と合成イベントだけの静的デモ**を別途レビューします。ランタイム、書き込みAPI、実際の記録、実際の共有URL、待機リストを公開物に入れない構成です。公開はオーナー承認後のみ。確認時は未ログインのPCとスマートフォンで、入口・画像/GIF・リンク・表示を操作します。PyPIの新しい版を出す場合も、別途ビルド・wheelスモーク・公開承認が必要です。
