"""CXL.mem 68B TX-02 reference model for the team's supported H/G formats.

Supported TX formats (team scope):
  Host M2S: H4, H5, G4, G5, G0 and All-Data Flit.
  Device S2M: H3, H4, G4, G5, G0 and All-Data Flit.

H6/MAC, S2M MDH H5/G6, CXL.cache messages, 32B transfers, control flits,
arbitration and CRC are outside this TX-02 project subset. This module encodes
the selected slot formats and the 32-bit protocol header into a 512-bit
payload. TX-04 still owns selection/commit; TX-05 owns CRC.

Input API:
  messages: FIFO heads for CH0, ordered oldest first. Host messages are
            {"kind":"REQ", ...message fields...}; device messages are
            {"kind":"NDR", ...message fields...}.
  data_transfer: None or {"header":{...RWD/DRS fields...}, "chunks":[4 x
                  128-bit chunks], "be":0/1, "dbem":64-bit mask}.
  tx_crd_cnt: packed 20-bit credit count, [9:0]=CH0 and [19:10]=CH1.
  hdr_crd: CTL-04's 12-bit {RspCrd, DataCrd, ReqCrd} output, consumed by TX-02.

TX-01 raw message serialization (each FIFO head is 80 bits, low bit first):
  REQ: MemOpcode[3:0], SnpType[6:4], MetaField[8:7], MetaValue[10:9],
       Tag[26:11], Address[51:5][73:27], TC[75:74], LD-ID[79:76].
  RWD: MemOpcode[3:0], SnpType[6:4], MetaField[8:7], MetaValue[10:9],
       Tag[26:11], Address[51:6][72:27], Poison[73], LD-ID[77:74], TC[79:78].
  NDR: Opcode[2:0], MetaField[4:3], MetaValue[6:5], Tag[22:7],
       DevLoad[24:23], LD-ID[28:25], reserved [79:29]=0.
  DRS: NDR fields above, Poison[29], reserved [79:30]=0.
  Valid is carried by q_head_valid, not duplicated in the 80-bit word.

Message fields:
  REQ: mem_opcode, snp_type, meta_field, meta_value, tag, address, tc, ld_id,
       valid (defaults 1).
  RWD: same fields plus poison. Address[51:6] is encoded; low 6 bits ignored.
  NDR: opcode, meta_field, meta_value, tag, devload, ld_id, valid.
  DRS: opcode, meta_field, meta_value, tag, poison, ld_id, devload, valid.
The canonical fields are encoded into the figure layouts. A request queue may
contain up to four heads; per-flit protocol limits and credits select what pops.

BE chunk: DBEM bits [31:0] occupy slot bits [31:0], DBEM [63:32] occupy
slot bits [63:32], and slot bits [127:64] are zero/reserved (CXL 3.0 Fig 4-14).
"""


FMT_G0 = 0
FMT_H3 = 3
FMT_H4 = 4
FMT_H5 = 5
FMT_G4 = 4
FMT_G5 = 5

CH0 = 0
CH1 = 1
TX_CREDIT_BITS = 20
CREDIT_WIDTH = 10
CREDIT_MASK = (1 << CREDIT_WIDTH) - 1


class Slot:
    def __init__(self, kind="EMPTY", fmt=0, payload=0, message_kinds=None):
        self.kind = kind
        self.fmt = fmt
        self.payload = payload
        self.message_kinds = [] if message_kinds is None else list(message_kinds)


class Candidate:
    def __init__(self, adf_owed=False):
        self.valid = False
        self.is_adf = False
        self.has_data_header = False
        self.pack_flit_valid = False
        self.pack_is_adf = False
        self.pack_adf_owed = adf_owed
        self.slots = [Slot(), Slot(), Slot(), Slot()]
        self.header = {}
        self.pack_flit_data = 0
        self.candidate_pop_count = [0, 0]
        self.popped_ch0 = []
        self.popped_ch1 = []
        self.last_channel_served = None
        self.old_chunks_sent = 0
        self.new_chunks = []
        self.new_chunks_sent = 0
        self.rollover_after = 0


class Tx02Packer:
    def __init__(self, port_is_device=False):
        self.port_is_device = bool(port_is_device)
        self.rollover = []
        self.rr_ptr = CH0
        self.candidate = None
        self.pack_pop_cnt = 0

    @staticmethod
    def _validate_fifo_heads(name, heads):
        if not isinstance(heads, (list, tuple)):
            raise TypeError(name + " must be a list or tuple of FIFO heads")
        if len(heads) > 4:
            raise ValueError(name + " supports at most four FIFO heads")
        for head in heads:
            if not isinstance(head, dict):
                raise TypeError(name + " entries must be message dictionaries")

    @staticmethod
    def pack_hdr_crd(req_crd, data_crd, rsp_crd):
        """Pack the signal-table bus {RspCrd, DataCrd, ReqCrd} into 12 bits."""
        for name, value in (("ReqCrd", req_crd), ("DataCrd", data_crd),
                            ("RspCrd", rsp_crd)):
            _check_uint(name, value, 4)
        return (rsp_crd << 8) | (data_crd << 4) | req_crd

    def _validate_header_credits(self, header, supplied):
        # Signal Tables: CTL-04 drives hdr_crd[11:0] to TX-02 as
        # {RspCrd[3:0], DataCrd[3:0], ReqCrd[3:0]}.
        if isinstance(supplied, int):
            _check_uint("hdr_crd", supplied, 12)
            supplied = {
                "ReqCrd": supplied & 0xF,
                "DataCrd": (supplied >> 4) & 0xF,
                "RspCrd": (supplied >> 8) & 0xF,
            }
        elif not isinstance(supplied, dict):
            raise TypeError("hdr_crd must be a 12-bit integer")
        names = ("ReqCrd", "DataCrd", "RspCrd")
        # Header credits advertise the local receive buffers: a host receives
        # S2M NDR/DRS; a device receives M2S Req/RwD. This is the opposite
        # direction from the TX credit counters consumed by outgoing messages.
        allowed = {"DataCrd", "ReqCrd"} if self.port_is_device else {"DataCrd", "RspCrd"}
        for name in names:
            value = _credit_nibble(supplied, name)
            if name not in allowed and value != 0:
                raise ValueError(name + " is reserved for this port role and must be zero")
            if value != 0 and (value & 0x8) == 0:
                raise ValueError(name + " must be zero or have valid bit 3 set")
            header[name] = value

    @staticmethod
    def pack_tx_crd_cnt(ch0_credit, ch1_credit):
        _check_uint("CH0 credit", ch0_credit, 10)
        _check_uint("CH1 credit", ch1_credit, 10)
        return (ch1_credit << 10) | ch0_credit

    @staticmethod
    def get_credit(tx_crd_cnt, channel):
        _check_uint("tx_crd_cnt", tx_crd_cnt, TX_CREDIT_BITS)
        if channel not in (CH0, CH1):
            raise ValueError("channel must be CH0 or CH1")
        return (tx_crd_cnt >> (channel * CREDIT_WIDTH)) & CREDIT_MASK

    def credit_channel_for(self, message_kind):
        mapping = ({"REQ": CH0, "RWD": CH1} if not self.port_is_device
                   else {"NDR": CH0, "DRS": CH1})
        if message_kind not in mapping:
            raise ValueError("unsupported TX message kind: " + str(message_kind))
        return mapping[message_kind]

    def credit_field_for(self, message_kind):
        """Header credit counter consumed by this locally transmitted message."""
        channel = self.credit_channel_for(message_kind)
        if channel == CH1:
            return "DataCrd"
        return "RspCrd" if self.port_is_device else "ReqCrd"

    def build_candidate_from_tx01(self, q_head_valid, q_head_msg,
                                  q_head_data, q_head_dattr, q_head_dbem,
                                  tx_crd_cnt, hdr_ak=0, hdr_crd=None,
                                  adf_resv_ok=True):
        """TX-01 named-interface adapter around the slot-packing engine.

        q_head_valid is the exact 8-bit vector: CH0 heads at [3:0], and the
        single CH1 data head at bit 4 ([7:5] are unused). q_head_msg is the raw
        640-bit TX-01 vector: entry i occupies [80*i +: 80]. Each valid entry
        is decoded using the compact queue serialization documented above.
        A list of decoded dictionaries is still accepted for direct scheduler
        unit use; the TX-01 integration path should pass the raw integer.
        """
        _check_uint("q_head_valid", q_head_valid, 8)
        _check_uint("q_head_data", q_head_data, 512)
        _check_uint("q_head_dattr", q_head_dattr, 2)
        _check_uint("q_head_dbem", q_head_dbem, 64)
        if q_head_valid & 0xE0:
            raise ValueError("q_head_valid[7:5] are unused and must be zero")
        if isinstance(q_head_msg, int):
            _check_uint("q_head_msg", q_head_msg, 640)
            head_words = [(q_head_msg >> (80 * index)) & ((1 << 80) - 1)
                          for index in range(8)]
            raw_heads = True
        elif isinstance(q_head_msg, (list, tuple)) and len(q_head_msg) == 8:
            head_words = list(q_head_msg)
            raw_heads = False
        else:
            raise TypeError("q_head_msg must be a 640-bit integer or eight decoded heads")
        ch0_mask = q_head_valid & 0x0F
        if ch0_mask not in (0, 1, 3, 7, 15):
            raise ValueError("CH0 valid heads must be a contiguous FIFO prefix")
        ch0_kind = "NDR" if self.port_is_device else "REQ"
        messages = []
        for index in range(4):
            if ch0_mask & (1 << index):
                message = (decode_tx01_message(
                    head_words[index], ch0_kind) if raw_heads else head_words[index])
                if not isinstance(message, dict) or message.get("kind") != ch0_kind:
                    raise ValueError("valid CH0 head must be a decoded " + ch0_kind)
                messages.append(message)

        transfer = None
        if q_head_valid & (1 << 4):
            data_kind = "DRS" if self.port_is_device else "RWD"
            header = (decode_tx01_message(head_words[4], data_kind)
                      if raw_heads else head_words[4])
            if not isinstance(header, dict):
                raise ValueError("valid CH1 head requires a decoded header dictionary")
            sz = q_head_dattr & 1
            be = (q_head_dattr >> 1) & 1
            if sz != 1:
                raise ValueError("this TX profile supports 64B transfers only (Sz=1)")
            if self.port_is_device and be:
                raise ValueError("S2M DRS does not permit BE")
            chunks = [(q_head_data >> (128 * lane)) & ((1 << 128) - 1)
                      for lane in range(4)]
            transfer = {"header": header, "chunks": chunks,
                        "be": be, "dbem": q_head_dbem}
        return self.build_candidate(messages=messages, data_transfer=transfer,
                                    tx_crd_cnt=tx_crd_cnt, hdr_ak=hdr_ak,
                                    hdr_crd=hdr_crd, adf_resv_ok=adf_resv_ok)

    def header_credit_field_for_received_message(self, message_kind):
        """Credit field this port advertises for messages it receives.

        Host receives S2M NDR/DRS; Device receives M2S Req/RwD. This direction
        is intentionally distinct from credit_field_for(), which gates TX.
        """
        mapping = ({"NDR": "RspCrd", "DRS": "DataCrd"}
                   if not self.port_is_device else
                   {"REQ": "ReqCrd", "RWD": "DataCrd"})
        if message_kind not in mapping:
            raise ValueError("unsupported received message kind: " + str(message_kind))
        return mapping[message_kind]

    def build_candidate(self, messages=None, data_transfer=None, data_transfers=None,
                        tx_crd_cnt=0, hdr_ak=0, hdr_crd=None,
                        adf_resv_ok=True):
        """Build a candidate without state changes; commit only on TX-04 accept."""
        if self.candidate is not None:
            raise ValueError("Commit or discard the previous candidate first")
        self.pack_pop_cnt = 0
        if len(self.rollover) > 5:
            raise ValueError("rollover queue cannot exceed five chunks")
        if messages is None:
            messages = []
        self._validate_fifo_heads("messages", messages)
        if data_transfers is not None:
            if data_transfer is not None:
                raise ValueError("use data_transfer or data_transfers, not both")
            self._validate_fifo_heads("data_transfers", data_transfers)
        else:
            data_transfers = [] if data_transfer is None else [data_transfer]
        self._validate_fifo_heads("data_transfers", data_transfers)
        if hdr_crd is None:
            # Idle/default CTL-04 value for stand-alone unit use. Integration
            # should wire the live 12-bit CTL-04 hdr_crd output explicitly.
            hdr_crd = 0
        _check_uint("tx_crd_cnt", tx_crd_cnt, TX_CREDIT_BITS)
        _check_uint("hdr_ak", hdr_ak, 1)

        ch0_kind = "NDR" if self.port_is_device else "REQ"
        for message in messages:
            if message.get("kind") != ch0_kind:
                raise ValueError("messages must be CH0 " + ch0_kind + " FIFO heads")

        credits = [self.get_credit(tx_crd_cnt, CH0),
                   self.get_credit(tx_crd_cnt, CH1)]
        # CH1 is FIFO ordered. TX-02 consumes at most its oldest transfer head
        # in a flit; later heads remain queued for following candidates.
        transfer = self._normalize_transfer(data_transfers[0]) if data_transfers else None
        c = Candidate(adf_owed=(len(self.rollover) > 3))
        c.header = {
            "Type": 0,
            "Ak": hdr_ak,
            "BE": 0,
            "Sz": 0,
            "ReqCrd": 0,
            "DataCrd": 0,
            "RspCrd": 0,
        }
        self._validate_header_credits(c.header, hdr_crd)

        # Rollover >3 forces an all-data flit. No new headers or messages join.
        if len(self.rollover) > 3:
            c.valid = True
            c.is_adf = True
            for index in range(4):
                c.slots[index] = Slot("DATA", FMT_G0, self.rollover[index])
            c.old_chunks_sent = 4
            c.rollover_after = len(self.rollover) - 4
            self._finalize_candidate(c)
            self.candidate = c
            return c

        # Existing data owns Slots 1..R; Slot 0 remains independently usable.
        old_count = len(self.rollover)
        for offset in range(old_count):
            c.slots[offset + 1] = Slot("DATA", FMT_G0, self.rollover[offset])
        c.old_chunks_sent = old_count

        ch0_count = 0
        ch1_count = 0
        # Project TX profile: at most two NDRs or two REQs in one flit.
        ch0_max_per_flit = 2
        ch0_limit = min(len(messages), credits[CH0], ch0_max_per_flit)
        data_eligible = transfer is not None and credits[CH1] > 0

        # Slot 0 is selected by the round-robin preference. Device H3 can
        # combine one NDR with a DRS header; device H4 can carry two NDRs.
        slot0_data_eligible = data_eligible and (not self.port_is_device or ch0_limit > 0)
        slot0_choice = self._first_channel(slot0_data_eligible, ch0_limit > 0)
        if slot0_choice == CH1:
            chunks_in_slot0_followers = 3 - old_count
            if data_eligible and self._reservation_ok(
                    len(transfer["chunks"]), chunks_in_slot0_followers, adf_resv_ok):
                self._place_transfer(c, transfer, slot_index=0, ndr_messages=messages,
                                     ndr_available=min(ch0_limit, 1) if self.port_is_device else 0)
                ch1_count = 1
                if self.port_is_device and ch0_limit > 0:
                    ch0_count = 1
            else:
                slot0_choice = CH0 if ch0_limit > 0 else None

        if slot0_choice in (CH0, CH1):
            c.last_channel_served = slot0_choice

        if slot0_choice == CH0 and ch0_limit > 0:
            if self.port_is_device:
                ndr_take = min(2, ch0_limit)
                # Leave an NDR head for a following S2M G4 when a data
                # transfer can legally occupy a generic slot in this flit.
                if data_eligible and old_count < 3 and ndr_take == 2:
                    ndr_take = 1
                c.slots[0] = Slot("MESSAGE_GROUP", FMT_H4,
                                  _encode_ndr_pair(messages[:ndr_take], base=4),
                                  ["NDR"] * ndr_take)
                ch0_count = ndr_take
                c.popped_ch0.extend(messages[:ndr_take])
            else:
                c.slots[0] = Slot("MESSAGE", FMT_H5,
                                  _encode_m2s_req(messages[0], slot0=True), ["REQ"])
                ch0_count = 1
                c.popped_ch0.append(messages[0])

        # If the DRS/RwD header was placed in Slot 0, fill the next available
        # generic slots with its data, after the older rollover chunks.
        if ch1_count:
            c.popped_ch1.append(data_transfers[0])
            self._pack_new_data_after_header(c, transfer, start_slot=old_count + 1)

        turn = (1 - slot0_choice) if slot0_choice in (CH0, CH1) else self.rr_ptr
        generic_slot = 1
        while generic_slot <= 3:
            if c.slots[generic_slot].kind != "EMPTY":
                generic_slot += 1
                continue

            ch0_left = ch0_limit - ch0_count
            ch1_left = (data_eligible and ch1_count == 0 and
                        (not self.port_is_device or ch0_left > 0))
            if ch0_left <= 0:
                ch0_left = 0
            chosen = self._first_channel(ch1_left, ch0_left > 0, preferred=turn)

            if chosen == CH1:
                chunks_after_header = 3 - generic_slot
                if not self._reservation_ok(len(transfer["chunks"]),
                                            chunks_after_header, adf_resv_ok):
                    chosen = CH0 if ch0_left > 0 else None
                else:
                    if self.port_is_device:
                        ndr_take = min(2, ch0_left)
                        ndrs = messages[ch0_count:ch0_count + ndr_take]
                        c.slots[generic_slot] = Slot(
                            "DATA_HEADER_GROUP", FMT_G4,
                            _encode_s2m_g4(transfer["header"], ndrs),
                            ["DRS"] + ["NDR"] * ndr_take)
                        ch0_count += ndr_take
                        c.popped_ch0.extend(ndrs)
                    else:
                        c.slots[generic_slot] = Slot(
                            "DATA_HEADER", FMT_G5,
                            _encode_m2s_rwd(transfer["header"], generic=True), ["RWD"])
                    ch1_count = 1
                    c.popped_ch1.append(data_transfers[0])
                    c.last_channel_served = CH1
                    self._pack_new_data_after_header(c, transfer,
                                                     start_slot=generic_slot + 1)
                    # One Data Header per flit. Its chunks consume all remaining
                    # available generic slots, so no later slot is allocated.
                    break

            if chosen == CH0:
                if self.port_is_device:
                    ndr_take = min(2, ch0_left)
                    ndrs = messages[ch0_count:ch0_count + ndr_take]
                    c.slots[generic_slot] = Slot(
                        "MESSAGE_GROUP", FMT_G5,
                        _encode_ndr_pair(ndrs, base=0), ["NDR"] * ndr_take)
                    ch0_count += ndr_take
                    c.popped_ch0.extend(ndrs)
                else:
                    message = messages[ch0_count]
                    c.slots[generic_slot] = Slot(
                        "MESSAGE", FMT_G4,
                        _encode_m2s_req(message, slot0=False), ["REQ"])
                    ch0_count += 1
                    c.popped_ch0.append(message)
                turn = CH1
                c.last_channel_served = CH0
                generic_slot += 1
                continue

            # No more credit-qualified messages can use this slot.
            generic_slot += 1

        c.candidate_pop_count = [ch0_count, ch1_count]
        if len(c.popped_ch0) != ch0_count or len(c.popped_ch1) != ch1_count:
            raise AssertionError("encoded CH0/CH1 messages must match candidate pop counts")
        c.has_data_header = (ch1_count > 0)
        c.header["Sz"] = 1 if c.has_data_header else 0
        c.header["BE"] = 1 if c.has_data_header and transfer["be"] else 0
        c.rollover_after = (len(self.rollover) - c.old_chunks_sent +
                            len(c.new_chunks) - c.new_chunks_sent)
        if c.rollover_after > 5:
            raise AssertionError("candidate exceeds the five-chunk rollover limit")
        c.valid = any(slot.kind != "EMPTY" for slot in c.slots)
        self._finalize_candidate(c)
        self.candidate = c
        return c

    def _first_channel(self, ch1_available, ch0_available, preferred=None):
        turn = self.rr_ptr if preferred is None else preferred
        if turn == CH1:
            if ch1_available:
                return CH1
            if ch0_available:
                return CH0
        else:
            if ch0_available:
                return CH0
            if ch1_available:
                return CH1
        return None

    def _normalize_transfer(self, data_transfer):
        if data_transfer is None:
            return None
        header = data_transfer.get("header", {})
        if not isinstance(header, dict):
            raise TypeError("data_transfer.header must be a field dictionary")
        chunks = list(data_transfer.get("chunks", []))
        if len(chunks) != 4:
            raise ValueError("This team profile supports 64-byte data transfers only")
        for value in chunks:
            _check_uint("data chunk", value, 128)
        be = data_transfer.get("be", 0)
        _check_uint("be", be, 1)
        be = bool(be)
        dbem = data_transfer.get("dbem", 0)
        _check_uint("dbem", dbem, 64)
        if self.port_is_device and be:
            raise ValueError("S2M DRS does not permit BE")
        if self.port_is_device:
            _validate_s2m_drs(header)
        else:
            _validate_m2s_rwd(header)
        out_chunks = chunks[:]
        if be:
            out_chunks.append(dbem)  # 64-bit mask is low half; upper 64 are RSVD zero.
        return {"header": header, "chunks": out_chunks, "be": be}

    def _reservation_ok(self, chunk_total, slots_available, adf_resv_ok):
        chunks_sent_now = min(chunk_total, max(0, slots_available))
        pending_after = chunk_total - chunks_sent_now
        return pending_after <= 5 and (pending_after < 4 or bool(adf_resv_ok))

    def _place_transfer(self, candidate, transfer, slot_index, ndr_messages,
                        ndr_available):
        if self.port_is_device:
            ndrs = ndr_messages[:ndr_available]
            fmt = FMT_H3
            encoded = _encode_s2m_h3(transfer["header"], ndrs[0] if ndrs else None)
            kinds = ["DRS"] + (["NDR"] if ndrs else [])
        else:
            fmt = FMT_H4 if slot_index == 0 else FMT_G5
            encoded = _encode_m2s_rwd(transfer["header"], generic=(slot_index != 0))
            kinds = ["RWD"]
        candidate.slots[slot_index] = Slot("DATA_HEADER", fmt, encoded, kinds)
        if ndr_available and self.port_is_device:
            candidate.popped_ch0.extend(ndr_messages[:1])
        candidate.has_data_header = True
        candidate.new_chunks = transfer["chunks"][:]

    def _pack_new_data_after_header(self, candidate, transfer, start_slot):
        candidate.new_chunks = transfer["chunks"][:]
        for slot_index in range(start_slot, 4):
            if candidate.new_chunks_sent >= len(candidate.new_chunks):
                break
            chunk = candidate.new_chunks[candidate.new_chunks_sent]
            candidate.slots[slot_index] = Slot("DATA", FMT_G0, chunk)
            candidate.new_chunks_sent += 1

    def _finalize_candidate(self, candidate):
        candidate.pack_flit_valid = candidate.valid
        candidate.pack_is_adf = candidate.is_adf
        candidate.pack_adf_owed = candidate.rollover_after > 3
        candidate.pack_flit_data = self._encode_flit(candidate)

    def _encode_flit(self, candidate):
        if candidate.is_adf:
            flit = 0
            for index in range(4):
                _check_uint("ADF chunk", candidate.slots[index].payload, 128)
                flit |= candidate.slots[index].payload << (128 * index)
            return flit

        slot_codes = [slot.fmt for slot in candidate.slots]
        b0 = ((slot_codes[0] & 7) << 5) | ((candidate.header["Sz"] & 1) << 4)
        b0 |= ((candidate.header["BE"] & 1) << 3)
        b0 |= ((candidate.header["Ak"] & 1) << 2) | (candidate.header["Type"] & 1)
        b1 = ((slot_codes[3] & 3) << 6) | ((slot_codes[2] & 7) << 3) | (slot_codes[1] & 7)
        b2 = ((candidate.header["RspCrd"] & 0xF) << 4) | ((slot_codes[3] >> 2) & 1)
        b3 = ((candidate.header["DataCrd"] & 0xF) << 4) | (candidate.header["ReqCrd"] & 0xF)
        flit = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
        for index, slot in enumerate(candidate.slots):
            width = 96 if index == 0 else 128
            _check_uint("slot payload", slot.payload, width)
            flit |= slot.payload << (32 if index == 0 else 128 * index)
        return flit

    def commit(self, pack_commit=True):
        if self.candidate is None or not self.candidate.valid:
            raise ValueError("There is no valid candidate to commit")
        c = self.candidate
        if not pack_commit:
            self.pack_pop_cnt = 0
            self.candidate = None
            return 0
        self.rollover = (self.rollover[c.old_chunks_sent:] +
                         c.new_chunks[c.new_chunks_sent:])
        if c.last_channel_served is not None:
            self.rr_ptr = 1 - c.last_channel_served
        self.pack_pop_cnt = (c.candidate_pop_count[CH1] << 3) | c.candidate_pop_count[CH0]
        self.candidate = None
        return self.pack_pop_cnt

    def discard_candidate(self):
        self.candidate = None
        self.pack_pop_cnt = 0


def _take_bits(word, lsb, width):
    return (word >> lsb) & ((1 << width) - 1)


def decode_tx01_message(word, kind):
    """Decode one compact 80-bit TX-01 queue word into TX-02 fields.

    The queue serialization is an internal TX-01/TX-02 contract. CXL's
    Appendix A slot diagrams describe the *packed flit* placement; those
    layouts are applied later by the slot encoders below. ``Valid`` is
    provided by q_head_valid and is therefore set to one here.
    """
    _check_uint("TX-01 message word", word, 80)
    if kind == "REQ":
        return {
            "kind": kind,
            "mem_opcode": _take_bits(word, 0, 4),
            "snp_type": _take_bits(word, 4, 3),
            "meta_field": _take_bits(word, 7, 2),
            "meta_value": _take_bits(word, 9, 2),
            "tag": _take_bits(word, 11, 16),
            "address": _take_bits(word, 27, 47) << 5,
            "tc": _take_bits(word, 74, 2),
            "ld_id": _take_bits(word, 76, 4),
            "valid": 1,
        }
    if kind == "RWD":
        return {
            "kind": kind,
            "mem_opcode": _take_bits(word, 0, 4),
            "snp_type": _take_bits(word, 4, 3),
            "meta_field": _take_bits(word, 7, 2),
            "meta_value": _take_bits(word, 9, 2),
            "tag": _take_bits(word, 11, 16),
            "address": _take_bits(word, 27, 46) << 6,
            "poison": _take_bits(word, 73, 1),
            "ld_id": _take_bits(word, 74, 4),
            "tc": _take_bits(word, 78, 2),
            "valid": 1,
        }
    if kind in ("NDR", "DRS"):
        reserved_lsb = 30 if kind == "DRS" else 29
        if (word >> reserved_lsb) != 0:
            raise ValueError(kind + " reserved TX-01 message bits must be zero")
        message = {
            "kind": kind,
            "opcode": _take_bits(word, 0, 3),
            "meta_field": _take_bits(word, 3, 2),
            "meta_value": _take_bits(word, 5, 2),
            "tag": _take_bits(word, 7, 16),
            "devload": _take_bits(word, 23, 2),
            "ld_id": _take_bits(word, 25, 4),
            "valid": 1,
        }
        if kind == "DRS":
            message["poison"] = _take_bits(word, 29, 1)
        return message
    raise ValueError("kind must be REQ, RWD, NDR or DRS")


def _check_uint(name, value, width):
    if not isinstance(value, int):
        raise TypeError(name + " must be an integer")
    if value < 0 or value >= (1 << width):
        raise ValueError(name + " must fit in " + str(width) + " bits")


def _field(message, name, width, default=0):
    value = message.get(name, default)
    _check_uint(name, value, width)
    return value


def _put_byte(byte_list, index, value):
    _check_uint("encoded byte", value, 8)
    byte_list[index] = value


def _bytes_to_int(byte_list):
    result = 0
    for index, value in enumerate(byte_list):
        result |= value << (8 * index)
    return result


def _credit_nibble(hdr_crd, name):
    value = hdr_crd.get(name, 0)
    _check_uint(name, value, 4)
    return value


def _m2s_message_bytes(message, is_rwd):
    """Encode the H4/H5 message body at physical slot bytes 4..14."""
    b = [0] * 16
    opcode = _field(message, "mem_opcode", 4, message.get("opcode", 0))
    snp = _field(message, "snp_type", 3)
    meta_field = _field(message, "meta_field", 2)
    meta_value = _field(message, "meta_value", 2)
    tag = _field(message, "tag", 16)
    address = _field(message, "address", 52)
    tc = _field(message, "tc", 2)
    ld_id = _field(message, "ld_id", 4)
    valid = _field(message, "valid", 1, 1)

    b[4] = (snp << 5) | (opcode << 1) | valid
    b[5] = ((tag & 0xF) << 4) | (meta_value << 2) | meta_field
    b[6] = (tag >> 4) & 0xFF
    if is_rwd:
        address_field = address >> 6
        b[7] = (((address_field >> 42) & 0xF) << 4) | ((tag >> 12) & 0xF)
        for i in range(5):
            b[8 + i] = (address_field >> (34 - 8 * i)) & 0xFF
        poison = _field(message, "poison", 1)
        b[13] = ((ld_id & 7) << 5) | (tc << 3) | (poison << 2) | (address_field & 3)
    else:
        address_field = address >> 5
        b[7] = (((address_field >> 43) & 0xF) << 4) | ((tag >> 12) & 0xF)
        for i in range(5):
            b[8 + i] = (address_field >> (35 - 8 * i)) & 0xFF
        b[13] = ((ld_id & 7) << 5) | (tc << 3) | (address_field & 7)
    b[14] = (ld_id >> 3) & 1
    # Reserved bits, including byte 15, stay zero.
    return b


def _encode_m2s_req(message, slot0):
    b = _m2s_message_bytes(message, is_rwd=False)
    if slot0:
        return _bytes_to_int(b[4:16])
    # G4: Req + an invalid CXL.cache Data Header (all cache fields zero).
    return _bytes_to_int(b[4:15] + [0] * 5)


def _encode_m2s_rwd(message, generic):
    b = _m2s_message_bytes(message, is_rwd=True)
    if not generic:
        return _bytes_to_int(b[4:16])
    # G5: RwD + invalid CXL.cache Response (all response fields zero).
    return _bytes_to_int(b[4:15] + [0] * 5)


def _validate_m2s_rwd(message):
    _m2s_message_bytes(message, is_rwd=True)


def _s2m_ndr_base(message):
    return {
        "opcode": _field(message, "opcode", 3, message.get("mem_opcode", 0)),
        "meta_field": _field(message, "meta_field", 2),
        "meta_value": _field(message, "meta_value", 2),
        "tag": _field(message, "tag", 16),
        "devload": _field(message, "devload", 2),
        "ld_id": _field(message, "ld_id", 4),
        "valid": _field(message, "valid", 1, 1),
    }


def _s2m_drs_base(message):
    item = _s2m_ndr_base(message)
    item["poison"] = _field(message, "poison", 1)
    return item


def _encode_ndr_pair(messages, base):
    """Encode one or two NDRs using H4 (base=4) or G5 (base=0)."""
    if len(messages) > 2:
        raise ValueError("An H4/G5 NDR format carries at most two NDR messages")
    b = [0] * 16
    if len(messages) >= 1:
        first = _s2m_ndr_base(messages[0])
        p = base
        b[p] = (first["meta_value"] << 6) | (first["meta_field"] << 4) | (first["opcode"] << 1) | first["valid"]
        b[p + 1] = first["tag"] & 0xFF
        b[p + 2] = (first["tag"] >> 8) & 0xFF
        if len(messages) == 1:
            b[p + 3] = first["ld_id"]
            # DevLoad location differs by format but is the first NDR portion
            # in the shared pair layout; invalid second NDR remains zero.
            b[p + 7] = first["devload"] << 2
            if base == 4:
                # Slot0 has only bytes 4..15 available after the 32-bit header.
                return _bytes_to_int(b[4:16])
            return _bytes_to_int(b)
        second = _s2m_ndr_base(messages[1])
        b[p + 3] = (second["opcode"] << 5) | (second["valid"] << 4) | first["ld_id"]
        b[p + 4] = ((second["tag"] & 0xF) << 4) | (second["meta_value"] << 2) | second["meta_field"]
        b[p + 5] = (second["tag"] >> 4) & 0xFF
        b[p + 6] = ((second["ld_id"] & 0xF) << 4) | ((second["tag"] >> 12) & 0xF)
        b[p + 7] = (first["devload"] << 2) | second["devload"]
    if base == 4:
        # H4 message content starts after the 32-bit flit header.
        return _bytes_to_int(b[4:16])
    return _bytes_to_int(b)


def _encode_s2m_drs_prefix(message, generic):
    """Return 5-byte DRS prefix used by H3/G4."""
    drs = _s2m_drs_base(message)
    b = [0] * 5
    b[0] = (drs["meta_value"] << 6) | (drs["meta_field"] << 4) | (drs["opcode"] << 1) | drs["valid"]
    b[1] = drs["tag"] & 0xFF
    b[2] = (drs["tag"] >> 8) & 0xFF
    b[3] = (drs["devload"] << 5) | (drs["ld_id"] << 1) | drs["poison"]
    b[4] = 0
    return b


def _encode_s2m_h3(drs_message, ndr_message=None):
    b = [0] * 16
    b[4:9] = _encode_s2m_drs_prefix(drs_message, generic=False)
    if ndr_message is not None:
        ndr = _s2m_ndr_base(ndr_message)
        b[9] = (ndr["meta_value"] << 6) | (ndr["meta_field"] << 4) | (ndr["opcode"] << 1) | ndr["valid"]
        b[10] = ndr["tag"] & 0xFF
        b[11] = (ndr["tag"] >> 8) & 0xFF
        b[12] = (ndr["devload"] << 4) | ndr["ld_id"]
    return _bytes_to_int(b[4:16])


def _encode_s2m_g4(drs_message, ndr_messages):
    b = [0] * 16
    b[0:5] = _encode_s2m_drs_prefix(drs_message, generic=True)
    if ndr_messages:
        # The G4 NDR pair starts at byte 5 and uses DevLoad* in byte 12.
        pair = _encode_ndr_pair(ndr_messages, base=5)
        pair_bytes = [(pair >> (8 * i)) & 0xFF for i in range(16)]
        for i in range(5, 13):
            b[i] = pair_bytes[i]
    return _bytes_to_int(b)


def _validate_s2m_drs(message):
    _s2m_drs_base(message)


def print_candidate(candidate):
    print("valid:", candidate.pack_flit_valid,
          "is_adf:", candidate.pack_is_adf,
          "adf_owed:", candidate.pack_adf_owed)
    print("header:", candidate.header)
    print("slot | fmt | kind(s) | payload")
    print("-----+-----+---------+----------------")
    for index, slot in enumerate(candidate.slots):
        print(index, "   |", slot.fmt, " |", ",".join(slot.message_kinds), "|", hex(slot.payload))
    print("candidate pop count CH0/CH1:", candidate.candidate_pop_count)
    print("rollover after commit:", candidate.rollover_after)
    print("pack_flit_data:", hex(candidate.pack_flit_data))


if __name__ == "__main__":
    tx = Tx02Packer(port_is_device=False)
    tx_credit = Tx02Packer.pack_tx_crd_cnt(ch0_credit=4, ch1_credit=2)
    candidate = tx.build_candidate(
        messages=[
            {"kind": "REQ", "mem_opcode": 1, "snp_type": 0,
             "tag": 0x1234, "address": 0x1000, "ld_id": 1},
        ],
        data_transfer={
            "header": {"mem_opcode": 2, "snp_type": 0,
                       "tag": 0x5678, "address": 0x2000, "ld_id": 2},
            "chunks": [0x10, 0x11, 0x12, 0x13],
            "be": True,
            "dbem": 0x0123456789ABCDEF,
        },
        tx_crd_cnt=tx_credit,
        hdr_ak=0,
    )
    print_candidate(candidate)
