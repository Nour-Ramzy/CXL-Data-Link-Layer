"""TX-01 message queues for the CXL.mem 68B TX-02 model.

The queues store compact 80-bit message words. Their bit layout is the
TX-01/TX-02 boundary contract documented in ``TX01_TX02_interface.md``;
TX-02 decodes those words and then places the fields in CXL flit slots.
TX-01 owns buffering and FIFO ordering only. It does not check credits.

Run as a plain Python model; no third-party packages are required.
"""


MSG_WIDTH = 80
DATA_WIDTH = 512
DBEM_WIDTH = 64
FIFO_DEPTH = 8
NUM_CH0_HEADS = 4
NUM_CH1_HEADS = 1


def _mask(width):
    return (1 << width) - 1


def _check_uint(name, value, width):
    if not isinstance(value, int):
        raise TypeError(name + " must be an integer")
    if value < 0 or value > _mask(width):
        raise ValueError(name + " must fit in " + str(width) + " bits")


def _field(fields, name, width, default=0, alias=None):
    if name in fields:
        value = fields[name]
    elif alias is not None and alias in fields:
        value = fields[alias]
    else:
        value = default
    _check_uint(name, value, width)
    return value


def _put(word, lsb, width, value):
    _check_uint("message field", value, width)
    return word | (value << lsb)


class TX01_Message_Queues:
    """Two independent depth-eight FIFOs with TX-02-compatible head outputs.

    ``port_is_device`` selects channel meaning:
      Host: CH0=REQ, CH1=RWD.
      Device: CH0=NDR, CH1=DRS.

    On each rising edge the model applies the accepted TX-02 pop counts, then
    accepts input pushes using ``pl_tx_ready`` sampled before the edge. This
    mirrors a synchronous ready/valid interface and preserves FIFO order.
    """

    NUM_CHANNELS = 2
    FIFO_DEPTH = FIFO_DEPTH
    MSG_WIDTH = MSG_WIDTH
    DATA_WIDTH = DATA_WIDTH
    DBEM_WIDTH = DBEM_WIDTH
    NUM_CH0_HEADS = NUM_CH0_HEADS
    NUM_CH1_HEADS = NUM_CH1_HEADS

    def __init__(self, port_is_device=False):
        if not isinstance(port_is_device, bool):
            raise TypeError("port_is_device must be bool")
        self.port_is_device = port_is_device
        self.reset()

    @staticmethod
    def encode_message(kind, fields):
        """Pack named message fields into one 80-bit TX-01 queue word.

        ``Valid`` is not serialized because it is carried by q_head_valid.
        Address bits below the alignment required by each message are dropped:
        REQ stores Address[51:5], and RWD stores Address[51:6].
        """
        if not isinstance(fields, dict):
            raise TypeError("fields must be a dictionary")
        if kind == "REQ":
            address = _field(fields, "address", 52)
            word = 0
            word = _put(word, 0, 4, _field(fields, "mem_opcode", 4, alias="opcode"))
            word = _put(word, 4, 3, _field(fields, "snp_type", 3))
            word = _put(word, 7, 2, _field(fields, "meta_field", 2))
            word = _put(word, 9, 2, _field(fields, "meta_value", 2))
            word = _put(word, 11, 16, _field(fields, "tag", 16))
            word = _put(word, 27, 47, address >> 5)
            word = _put(word, 74, 2, _field(fields, "tc", 2))
            word = _put(word, 76, 4, _field(fields, "ld_id", 4))
            return word
        if kind == "RWD":
            address = _field(fields, "address", 52)
            word = 0
            word = _put(word, 0, 4, _field(fields, "mem_opcode", 4, alias="opcode"))
            word = _put(word, 4, 3, _field(fields, "snp_type", 3))
            word = _put(word, 7, 2, _field(fields, "meta_field", 2))
            word = _put(word, 9, 2, _field(fields, "meta_value", 2))
            word = _put(word, 11, 16, _field(fields, "tag", 16))
            word = _put(word, 27, 46, address >> 6)
            word = _put(word, 73, 1, _field(fields, "poison", 1))
            word = _put(word, 74, 4, _field(fields, "ld_id", 4))
            word = _put(word, 78, 2, _field(fields, "tc", 2))
            return word
        if kind in ("NDR", "DRS"):
            word = 0
            word = _put(word, 0, 3, _field(fields, "opcode", 3, alias="mem_opcode"))
            word = _put(word, 3, 2, _field(fields, "meta_field", 2))
            word = _put(word, 5, 2, _field(fields, "meta_value", 2))
            word = _put(word, 7, 16, _field(fields, "tag", 16))
            word = _put(word, 23, 2, _field(fields, "devload", 2))
            word = _put(word, 25, 4, _field(fields, "ld_id", 4))
            if kind == "DRS":
                word = _put(word, 29, 1, _field(fields, "poison", 1))
            return word
        raise ValueError("kind must be REQ, RWD, NDR or DRS")

    @staticmethod
    def pack_message_bus(ch0_word=0, ch1_word=0):
        """Combine two 80-bit messages into pl_tx_msg[159:0]."""
        _check_uint("CH0 message", ch0_word, MSG_WIDTH)
        _check_uint("CH1 message", ch1_word, MSG_WIDTH)
        return (ch1_word << MSG_WIDTH) | ch0_word

    def encode_input_bus(self, ch0_fields=None, ch1_fields=None):
        """Convenience helper that encodes the configured channel types."""
        ch0_kind = "NDR" if self.port_is_device else "REQ"
        ch1_kind = "DRS" if self.port_is_device else "RWD"
        ch0_word = 0 if ch0_fields is None else self.encode_message(ch0_kind, ch0_fields)
        ch1_word = 0 if ch1_fields is None else self.encode_message(ch1_kind, ch1_fields)
        return self.pack_message_bus(ch0_word, ch1_word)

    def reset(self):
        self.fifo = [[None for _ in range(FIFO_DEPTH)] for _ in range(self.NUM_CHANNELS)]
        self.fifo_wr_ptr = [0, 0]
        self.fifo_rd_ptr = [0, 0]
        self.fifo_count = [0, 0]

    def _fifo_full(self, channel):
        return self.fifo_count[channel] == FIFO_DEPTH

    def _fifo_head(self, channel, offset=0):
        if offset < 0 or offset >= self.fifo_count[channel]:
            return None
        index = (self.fifo_rd_ptr[channel] + offset) % FIFO_DEPTH
        return self.fifo[channel][index]

    def comb(self):
        ready = [int(not self._fifo_full(channel)) for channel in range(2)]
        q_head_valid = 0
        q_head_msg = 0
        q_head_data = 0
        q_head_dattr = 0
        q_head_dbem = 0

        for offset in range(NUM_CH0_HEADS):
            entry = self._fifo_head(0, offset)
            if entry is not None:
                q_head_valid |= 1 << offset
                q_head_msg |= entry["msg"] << (MSG_WIDTH * offset)

        entry = self._fifo_head(1, 0)
        if entry is not None:
            q_head_valid |= 1 << 4
            q_head_msg |= entry["msg"] << (MSG_WIDTH * 4)
            q_head_data = entry["data"]
            q_head_dattr = entry["sz"] | (entry["be_present"] << 1)
            q_head_dbem = entry["dbem"]

        return {
            "pl_tx_ready": ready,
            "q_head_valid": q_head_valid,
            "q_head_msg": q_head_msg,
            "q_head_data": q_head_data,
            "q_head_dattr": q_head_dattr,
            "q_head_dbem": q_head_dbem,
        }

    @staticmethod
    def _normalize_valid(value):
        if isinstance(value, (list, tuple)):
            if len(value) != 2:
                raise ValueError("pl_tx_valid sequence must contain two bits")
            _check_uint("pl_tx_valid CH0", value[0], 1)
            _check_uint("pl_tx_valid CH1", value[1], 1)
            return [value[0], value[1]]
        _check_uint("pl_tx_valid", value, 2)
        return [value & 1, (value >> 1) & 1]

    def _decode_pop_count(self, pack_pop_cnt):
        _check_uint("pack_pop_cnt", pack_pop_cnt, 6)
        pop = [pack_pop_cnt & 0x7, (pack_pop_cnt >> 3) & 0x7]
        if pop[0] > NUM_CH0_HEADS:
            raise ValueError("CH0 pop count exceeds four exposed heads")
        if pop[1] > NUM_CH1_HEADS:
            raise ValueError("CH1 pop count exceeds one exposed head")
        if pop[0] > self.fifo_count[0] or pop[1] > self.fifo_count[1]:
            raise ValueError("pack_pop_cnt exceeds current FIFO occupancy")
        return pop

    def _pop(self, channel, count):
        for _ in range(count):
            self.fifo[channel][self.fifo_rd_ptr[channel]] = None
            self.fifo_rd_ptr[channel] = (self.fifo_rd_ptr[channel] + 1) % FIFO_DEPTH
            self.fifo_count[channel] -= 1

    def _push(self, channel, entry):
        write_index = self.fifo_wr_ptr[channel]
        self.fifo[channel][write_index] = entry
        self.fifo_wr_ptr[channel] = (write_index + 1) % FIFO_DEPTH
        self.fifo_count[channel] += 1

    def clock(self, pl_tx_valid, pl_tx_msg, pl_tx_data=0, pl_tx_dsz=0,
              pl_tx_dbe=0, pl_tx_dbem=0, pack_pop_cnt=0, rst_n=1):
        """Apply one rising edge and return the post-edge combinational view."""
        _check_uint("rst_n", rst_n, 1)
        if rst_n == 0:
            self.reset()
            return self.comb()

        _check_uint("pl_tx_msg", pl_tx_msg, 160)
        _check_uint("pl_tx_data", pl_tx_data, DATA_WIDTH)
        _check_uint("pl_tx_dsz", pl_tx_dsz, 1)
        _check_uint("pl_tx_dbe", pl_tx_dbe, 1)
        _check_uint("pl_tx_dbem", pl_tx_dbem, DBEM_WIDTH)
        valid = self._normalize_valid(pl_tx_valid)
        pop = self._decode_pop_count(pack_pop_cnt)
        ready_pre = self.comb()["pl_tx_ready"]

        for channel in range(2):
            self._pop(channel, pop[channel])

        msg_ch0 = pl_tx_msg & _mask(MSG_WIDTH)
        msg_ch1 = (pl_tx_msg >> MSG_WIDTH) & _mask(MSG_WIDTH)
        if valid[0] and ready_pre[0]:
            self._push(0, {"msg": msg_ch0, "data": 0, "sz": 0,
                           "be_present": 0, "dbem": 0})
        if valid[1] and ready_pre[1]:
            self._push(1, {"msg": msg_ch1, "data": pl_tx_data,
                           "sz": pl_tx_dsz, "be_present": pl_tx_dbe,
                           "dbem": pl_tx_dbem})
        return self.comb()

    def get_fifo_status(self):
        return {
            "fifo_count": self.fifo_count.copy(),
            "fifo_wr_ptr": self.fifo_wr_ptr.copy(),
            "fifo_rd_ptr": self.fifo_rd_ptr.copy(),
            "fifo_full": [self._fifo_full(0), self._fifo_full(1)],
            "fifo_empty": [self.fifo_count[0] == 0, self.fifo_count[1] == 0],
        }
