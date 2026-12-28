/-
  Đề tài 26 – ProjectCPM
  Hình thức hóa (M6) Định lý T1 & T2:
    1. Mọi đường đi hợp lệ trong DAG đều có độ dài <= T.
    2. Tồn tại ít nhất một đường găng từ đỉnh nguồn đến đỉnh kết thúc có độ dài = T.
    3. Mọi đường găng (gồm toàn cung chặt) kết thúc tại đỉnh đạt T đều có độ dài = T.
-/

namespace ProjectCPM

/-- Đồ thị có hướng không chu trình (DAG) được đánh số theo thứ tự tô pô:
    mọi cung (u, v) thỏa mãn chỉ số u < v. -/
structure DAG where
  n : Nat
  n_pos : 0 < n
  dur : Fin n → Nat
  adj : Fin n → Fin n → Prop
  topo : ∀ u v, adj u v → u.val < v.val

/-- Bảng lịch CPM (ES, LS, T) thỏa mãn các phương trình quy hoạch động trên DAG.
    Lưu ý: EF(v) = es v + dur v, LF(v) = ls v + dur v, slack(v) = ls v - es v. -/
structure CPMSchedule (G : DAG) where
  es : Fin G.n → Nat
  ls : Fin G.n → Nat
  T : Nat
  es_edge : ∀ u v, G.adj u v → es u + G.dur u ≤ es v
  es_exact : ∀ v, ((∀ u, ¬ G.adj u v) ∧ es v = 0) ∨
                  (∃ u, G.adj u v ∧ es v = es u + G.dur u)
  T_ge : ∀ v, es v + G.dur v ≤ T
  T_attained : ∃ v, es v + G.dur v = T
  ls_bound : ∀ v, ls v + G.dur v ≤ T
  ls_edge : ∀ u v, G.adj u v → ls u + G.dur u ≤ ls v

/-- Đường đi hợp lệ trong DAG kết thúc tại đỉnh `v` với tổng thời lượng đỉnh `len`. -/
inductive ValidPath (G : DAG) : List (Fin G.n) → Fin G.n → Nat → Prop where
  | single (v : Fin G.n) :
      ValidPath G [v] v (G.dur v)
  | snoc (p : List (Fin G.n)) (u v : Fin G.n) (len : Nat) :
      ValidPath G p u len →
      G.adj u v →
      ValidPath G (p ++ [v]) v (len + G.dur v)

/-- Đường găng từ một đỉnh nguồn (không có tiền nhiệm) đến đỉnh `v`:
    mọi đỉnh trên đường đều găng (es = ls) và mọi cung đều chặt (es v = es u + dur u). -/
inductive CritPath (G : DAG) (S : CPMSchedule G) :
    List (Fin G.n) → Fin G.n → Nat → Prop where
  | single (v : Fin G.n) :
      (∀ u, ¬ G.adj u v) →
      S.es v = 0 →
      S.es v = S.ls v →
      CritPath G S [v] v (G.dur v)
  | snoc (p : List (Fin G.n)) (u v : Fin G.n) (len : Nat) :
      CritPath G S p u len →
      G.adj u v →
      S.es v = S.es u + G.dur u →
      S.es v = S.ls v →
      CritPath G S (p ++ [v]) v (len + G.dur v)

/-- Mọi đường găng đều là đường đi hợp lệ. -/
theorem critPath_to_validPath (G : DAG) (S : CPMSchedule G)
    {p : List (Fin G.n)} {v : Fin G.n} {len : Nat}
    (hp : CritPath G S p v len) : ValidPath G p v len := by
  induction hp with
  | single v _ _ _ => exact ValidPath.single v
  | snoc p u v len _ hadj _ _ ih => exact ValidPath.snoc p u v len ih hadj

/-- Bổ đề 1 (T1): Độ dài mọi đường đi kết thúc tại `v` không vượt quá `EF(v) = es v + dur v`. -/
theorem validPath_length_le_ef (G : DAG) (S : CPMSchedule G)
    {p : List (Fin G.n)} {v : Fin G.n} {len : Nat}
    (hp : ValidPath G p v len) : len ≤ S.es v + G.dur v := by
  induction hp with
  | single v => omega
  | snoc p u v len _ hadj ih =>
    have hedge : S.es u + G.dur u ≤ S.es v := S.es_edge u v hadj
    omega

/-- Định lý 1 (T1 – Cận trên): Mọi đường đi hợp lệ trong DAG có độ dài không vượt quá `T`. -/
theorem validPath_length_le_T (G : DAG) (S : CPMSchedule G)
    {p : List (Fin G.n)} {v : Fin G.n} {len : Nat}
    (hp : ValidPath G p v len) : len ≤ S.T := by
  have h1 := validPath_length_le_ef G S hp
  have h2 := S.T_ge v
  omega

/-- Bổ đề 2 (Dự trữ không âm): Với mọi công việc `v`, `es v ≤ ls v`. -/
theorem es_le_ls (G : DAG) (S : CPMSchedule G) (v : Fin G.n) : S.es v ≤ S.ls v := by
  match S.es_exact v with
  | Or.inl h0 =>
    have h := h0.2
    omega
  | Or.inr ⟨u, hadj, heq⟩ =>
    have _ : u.val < v.val := G.topo u v hadj
    have ih : S.es u ≤ S.ls u := es_le_ls G S u
    have hls : S.ls u + G.dur u ≤ S.ls v := S.ls_edge u v hadj
    omega
termination_by v.val

/-- Bổ đề 3: Nếu `v` găng và cung `(u, v)` chặt thì `u` cũng găng. -/
theorem pred_critical (G : DAG) (S : CPMSchedule G) (u v : Fin G.n)
    (hadj : G.adj u v) (heq : S.es v = S.es u + G.dur u)
    (hcrit : S.es v = S.ls v) : S.es u = S.ls u := by
  have hle : S.es u ≤ S.ls u := es_le_ls G S u
  have hls : S.ls u + G.dur u ≤ S.ls v := S.ls_edge u v hadj
  omega

/-- Bổ đề 4: Từ mọi đỉnh găng `v`, tồn tại một đường găng kết thúc tại `v` có độ dài `es v + dur v`. -/
theorem exists_critPath_to (G : DAG) (S : CPMSchedule G) (v : Fin G.n)
    (hcrit : S.es v = S.ls v) :
    ∃ p, CritPath G S p v (S.es v + G.dur v) := by
  match S.es_exact v with
  | Or.inl ⟨hsrc, h0⟩ =>
    rw [h0, Nat.zero_add]
    exact ⟨[v], CritPath.single v hsrc h0 hcrit⟩
  | Or.inr ⟨u, hadj, heq⟩ =>
    have _ : u.val < v.val := G.topo u v hadj
    have hucrit : S.es u = S.ls u := pred_critical G S u v hadj heq hcrit
    match exists_critPath_to G S u hucrit with
    | ⟨p, hp⟩ =>
      rw [heq]
      exact ⟨p ++ [v], CritPath.snoc p u v (S.es u + G.dur u) hp hadj heq hcrit⟩
termination_by v.val

/-- ĐỊNH LÝ CHÍNH (T2 – Ứng viên M6):
    Trong mọi DAG có lịch CPM hợp lệ, tồn tại ít nhất một đường găng có độ dài đúng bằng `T`. -/
theorem exists_critical_path (G : DAG) (S : CPMSchedule G) :
    ∃ (t : Fin G.n) (p : List (Fin G.n)),
      S.es t + G.dur t = S.T ∧ CritPath G S p t S.T := by
  match S.T_attained with
  | ⟨t, ht⟩ =>
    have hle : S.es t ≤ S.ls t := es_le_ls G S t
    have hbd : S.ls t + G.dur t ≤ S.T := S.ls_bound t
    have hcrit : S.es t = S.ls t := by omega
    match exists_critPath_to G S t hcrit with
    | ⟨p, hp⟩ =>
      rw [ht] at hp
      exact ⟨t, p, ht, hp⟩

/-- Độ dài của mọi đường găng kết thúc tại `v` đúng bằng `EF(v) = es v + dur v`. -/
theorem critPath_length_eq_ef (G : DAG) (S : CPMSchedule G)
    {p : List (Fin G.n)} {v : Fin G.n} {len : Nat}
    (hp : CritPath G S p v len) : len = S.es v + G.dur v := by
  induction hp with
  | single v _ h0 _ => omega
  | snoc p u v len _ _ heq _ ih => omega

/-- ĐỊNH LÝ PHỤ (T2): Mọi đường găng từ nguồn tới đỉnh kết thúc đạt `T` đều có độ dài bằng `T`. -/
theorem critPath_to_terminal_length_eq_T (G : DAG) (S : CPMSchedule G)
    {p : List (Fin G.n)} {t : Fin G.n} {len : Nat}
    (hp : CritPath G S p t len) (ht : S.es t + G.dur t = S.T) : len = S.T := by
  have h := critPath_length_eq_ef G S hp
  omega

end ProjectCPM
