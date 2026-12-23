# MingWall3D 数据使用协议（中英双语版）
# MingWall3D Data Use Agreement (Bilingual)

> **适用数据集 / Covered Dataset：** `MingWall3D`（v1.0，中国河北省涞源县明长城四处历史廊道，共 33 块三维摄影测量纹理网格瓦片、758 万三角面片、配套最高 8K UV 纹理图集及预计算 `.npz` 多表示特征缓存）
> **受控分发门户 / Gated Hosting：** <https://huggingface.co/datasets/TanWeiJie123/MingWall3D>（Manual Approval / 人工审批）
> **审批开放时间 / Approval Policy：** 本数据集将在对应论文正式发表后开放审批获取；论文发表前提交的所有访问申请均不予审批通过。/ Access requests will be reviewed and approved only after formal publication of the associated paper; requests submitted prior to publication will not be approved.
> **永久 DOI / Permanent DOI：** <https://doi.org/10.57967/hf/12486>
> **数据许可 / License：** `CC BY-NC-SA 4.0`（附加本协议之非商业学术研究、禁止二次分发与文化遗产保护条款 / Subject to the non-commercial, non-redistribution, and heritage-protection terms below）

在下载、访问或使用本数据集（以下简称“数据集”）前，请使用方仔细阅读以下全部条款。下载或使用本数据集即视为使用方已完整阅读、充分理解并同意严格遵守本协议全部约定。

By downloading, accessing, or using the **MingWall3D** benchmark dataset (the "Dataset"), the user (the "User") acknowledges that they have read, understood, and agreed to be legally and ethically bound by all terms below.

---

### 第一条 许可使用范围（仅限非商业学术研究与文化遗产保护）
### Article 1. Permitted Use (Non-Commercial Academic Research & Heritage Conservation Only)

1. 本数据集仅授予使用方**非排他性、不可转让、不可再许可**的使用权，**严格限定于非商业性质的科学研究、三维分割算法评测、教学演示及无损文化遗产数字化保护（Scan-to-HBIM）研究**。
2. 未经数据集发布方书面授权，**严禁**将本数据集（包括三维 `.ply` 网格、UV 纹理图像、语义标注、预计算 `.npz` 特征缓存，以及直接基于本数据集训练的模型权重或衍生数据产品）用于任何商业产品开发、商业服务、付费 API、商业数据库构建或其他营利性活动。

1. The Dataset curators grant the User a **non-exclusive, non-transferable, non-sublicensable** license to use the Dataset **solely for non-commercial academic research, 3D segmentation benchmarking, educational instruction, and non-destructive cultural heritage conservation (Scan-to-HBIM) studies**.
2. Without prior written permission from the Dataset curators, **any commercial use**—including commercial product development, paid services, commercial APIs, proprietary databases, or for-profit deployment of the Dataset or its direct derivatives—is **strictly prohibited**.

---

### 第二条 禁止未经授权的二次分发与镜像托管
### Article 2. Prohibition on Unauthorized Redistribution and Mirroring

1. 使用方**不得**以任何形式将本数据集的全部或部分内容转售、镜像或重新上传至任何未经授权的公开网站、网盘、代码仓库或第三方数据平台。
2. 其他科研人员或合作团队如需使用本数据集，应通过官方代码仓库发布的正式下载渠道获取，并独立遵守本协议条款。
3. 同一高校或科研课题组内部可在指导教师或项目负责人监督下，于受控本地计算存储内共享用于同一非商业科研项目，项目负责人须对组内合规使用承担管理责任。

1. The User shall **not** resell, mirror, or re-upload the Dataset (in whole or in part) to any unauthorized public website, cloud drive, code repository, or third-party data platform.
2. External collaborators and other researchers wishing to use the Dataset must obtain it through the official release links provided in the project repository and independently comply with this Agreement.
3. Within a single academic research group, controlled local storage sharing is permitted among members directly participating in the same non-commercial project under the Principal Investigator's supervision.

---

### 第三条 文化遗产保护与合规使用
### Article 3. Cultural Heritage Protection and Responsible Compliance

1. 本数据集包含中国河北省涞源县明长城遗产廊道的高分辨率无人机斜摄影三维纹理网格及建筑构件语义标注。使用方须严格遵守《中华人民共和国文物保护法》、测绘地理信息相关法律法规以及国际文化遗产保护伦理准则（如《威尼斯宪章》）。
2. **严禁**利用本数据集中的三维几何结构、纹理或空间信息从事任何危害、破坏、非法勘探、盗掘或妨碍长城文化遗产保护的行为。
3. 在公开发表的学术论文、报告或演示文稿中展示局部样本三维可视化时，仅限用于学术分析与算法对比，不得整理或泄露可能危及文物本体安全的敏感点位信息。

1. The Dataset contains high-resolution UAV photogrammetric 3D textured meshes and architectural component annotations along Ming Dynasty Great Wall corridors in Laiyuan County, Hebei Province, China. The User must comply with the Law of the People's Republic of China on the Protection of Cultural Relics, applicable surveying regulations, and international heritage conservation ethics (e.g., the Venice Charter).
2. The User shall **never** use the 3D geometry, imagery, or spatial content of the Dataset for any activity that endangers, damages, facilitates unauthorized disturbance of, or compromises the preservation of cultural heritage sites.
3. Visual examples shown in scholarly publications or presentations must remain strictly for academic illustration and must not expose sensitive site-location inventories that could pose security risks to heritage monuments.

---

### 第四条 署名与引用义务
### Article 4. Attribution and Citation

1. 凡基于本数据集产出的学术论文、学位论文、技术报告、开源基准或学术演示，均须明确注明数据来源为 **MingWall3D**，并引用本仓库及其对应的正式学术论文。
2. 如使用方基于本数据集衍生出新的非商业学术标注或评测工具，建议遵循相同的 `CC BY-NC-SA 4.0` 共享原则并通知数据集维护方。

1. Any scholarly publication, thesis, technical report, open-source benchmark, or presentation utilizing the Dataset must explicitly acknowledge **MingWall3D** and cite the official repository and associated publication.
2. Any non-commercial derived annotations or evaluation utilities should be shared under compatible `CC BY-NC-SA 4.0` terms without redistributing the original raw meshes or texture atlases.

---

### 第五条 免责声明
### Article 5. Disclaimer and Liability

1. 本数据集按“现状”（"AS IS"）提供，发布方不对数据的绝对完整性、无误差性或对特定工程/商业用途的适用性作任何明示或默示担保。
2. 因使用方使用本数据集或违反本协议引发的一切法律责任、损失或纠纷，由使用方自行承担，数据集发布方及所属单位不承担任何直接或间接责任。
3. 本协议以中文与英文双语书就，两种文本具有同等约束力；如两种文本在解释上存在细微差异，以更严格保护文化遗产与禁止商业滥用的条款解释为准。

1. The Dataset is provided **"AS IS"** without warranty of any kind, express or implied, regarding completeness, accuracy, or fitness for any particular engineering or commercial purpose.
2. The User assumes full responsibility for any legal liability, damages, or disputes arising from their use of the Dataset or breach of this Agreement; the curators and their affiliated institutions bear no direct or indirect liability.
3. This Agreement is executed in both Chinese and English with equal force. In the event of any discrepancy in interpretation, the interpretation offering stricter cultural heritage protection and non-commercial compliance shall prevail.
