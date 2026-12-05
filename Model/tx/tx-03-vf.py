"""Combinational TX-03 control-flit generator for CXL 3.0 68B mode.

This module emits the 512-bit payload (the 16-bit CRC is TX-05's job).
There is no clocked state, arbitration, sequencing, CRC, or commit behavior.

Signal-table wiring: ``hdr_crd[11:0]`` is produced by CTL-04 and consumed by
TX-02. CTL-04's signal description also says it is used for LLCRD. Table 4
does not list it as a TX-03 port, so this model accepts it as an explicit
integration input for LLCRD; the RTL interface table must be updated/wired
accordingly before the model is treated as the final port contract.
"""

CTRL_RETRY_IDLE = 0
CTRL_RETRY_FRAME = 1
CTRL_RETRY_REQ = 2
CTRL_RETRY_ACK = 3
CTRL_LLCRD = 4
CTRL_INIT_PARAM = 5

LLCTRL_LLCRD = 0x0
LLCTRL_RETRY = 0x1
LLCTRL_INIT = 0xC

SUBTYPE_LLCRD_ACK = 0x1
SUBTYPE_RETRY_IDLE = 0x0
SUBTYPE_RETRY_REQ = 0x1
SUBTYPE_RETRY_ACK = 0x2
SUBTYPE_RETRY_FRAME = 0x3
SUBTYPE_INIT_PARAM = 0x8
CFG_VERSION_CXL_2_PLUS = 0b0010

FLIT_WIDTH = 512
CONTROL_PAYLOAD_LSB = 64  # Control payload[0] is flit bit 64 (byte 8).


def _check_uint(name, value, width):
    if not isinstance(value, int):
        raise TypeError(name + " must be an integer")
    if value < 0 or value >= (1 << width):
        raise ValueError(name + " must fit in " + str(width) + " bits")


def set_field(value, lsb, width, field_value):
    """Return value with an already validated unsigned field inserted."""
    _check_uint("field_value", field_value, width)
    mask = (1 << width) - 1
    value &= ~(mask << lsb)
    return value | (field_value << lsb)


class TX03_CTRL_GEN:
    """Pure combinational CXL.mem control-flit payload generator.

    Each ``evaluate`` call requires the complete documented TX-03 input set.
    Out-of-range integers raise ValueError; non-integers raise TypeError.
    Reserved and unused control kinds produce the documented deterministic
    values (reserved fields zero; ctrl_kind 6/7 produces an all-zero vector).
    """

    def build_common_header(self, llctrl, subtype, header_ak=0,
                            llcrd_credits=None):
        """Build common bytes 0..4; control payload is added at bit 64."""
        _check_uint("llctrl", llctrl, 4)
        _check_uint("subtype", subtype, 4)
        _check_uint("header_ak", header_ak, 1)
        flit = 1  # Byte 0 bit 0: Type=1. CTL_FMT[7:5], RV and reserved=0.
        flit |= header_ak << 2  # Byte 0 bit 2.

        if llcrd_credits is not None:
            req_crd, data_crd, rsp_crd = llcrd_credits
            for name, code in (("ReqCrd", req_crd),
                               ("DataCrd", data_crd),
                               ("RspCrd", rsp_crd)):
                _check_uint(name, code, 4)
                if code != 0 and (code & 0x8) == 0:
                    raise ValueError(name + " must be zero or have CXL.mem bit 3 set")
            flit |= rsp_crd << 20  # Byte 2[7:4].
            flit |= data_crd << 28  # Byte 3[7:4].
            flit |= req_crd << 24  # Byte 3[3:0].

        flit |= (subtype << 36) | (llctrl << 32)  # Byte 4.
        # Byte 1, byte 2[3:0], and bytes 5..7 remain zero/reserved.
        return flit

    def _make_flit(self, llctrl, subtype, payload=0, header_ak=0,
                   llcrd_credits=None):
        _check_uint("control payload", payload, 64)
        flit = self.build_common_header(llctrl, subtype, header_ak,
                                        llcrd_credits)
        flit |= payload << CONTROL_PAYLOAD_LSB
        _check_uint("ctrl_flit_data", flit, FLIT_WIDTH)
        return flit

    def build_retry_idle(self):
        return self._make_flit(LLCTRL_RETRY, SUBTYPE_RETRY_IDLE)

    def build_retry_frame(self):
        return self._make_flit(LLCTRL_RETRY, SUBTYPE_RETRY_FRAME)

    def build_retry_req(self, retry_req_eseq, retry_req_nr):
        _check_uint("retry_req_eseq", retry_req_eseq, 8)
        _check_uint("retry_req_nr", retry_req_nr, 10)
        num_retry = retry_req_nr & 0x1F
        num_phy_reinit = (retry_req_nr >> 5) & 0x1F
        payload = 0
        payload = set_field(payload, 0, 8, retry_req_eseq)
        payload = set_field(payload, 16, 5, num_retry)
        payload = set_field(payload, 21, 5, num_phy_reinit)
        return self._make_flit(LLCTRL_RETRY, SUBTYPE_RETRY_REQ, payload)

    def build_retry_ack(self, retry_ack_echo, llrb_empty, viral_tx_flag,
                        llrb_wrptr, llrb_numfree):
        _check_uint("retry_ack_echo", retry_ack_echo, 13)
        _check_uint("llrb_empty", llrb_empty, 1)
        _check_uint("viral_tx_flag", viral_tx_flag, 1)
        _check_uint("llrb_wrptr", llrb_wrptr, 8)
        _check_uint("llrb_numfree", llrb_numfree, 8)
        num_retry_echo = retry_ack_echo & 0x1F
        eseq_echo = (retry_ack_echo >> 5) & 0xFF
        payload = 0
        payload = set_field(payload, 0, 1, llrb_empty)
        payload = set_field(payload, 1, 1, viral_tx_flag)
        payload = set_field(payload, 3, 5, num_retry_echo)
        payload = set_field(payload, 8, 8, llrb_wrptr)
        payload = set_field(payload, 16, 8, eseq_echo)
        payload = set_field(payload, 24, 8, llrb_numfree)
        # LD-ID Vector[15:0] and remaining reserved payload bits stay zero.
        return self._make_flit(LLCTRL_RETRY, SUBTYPE_RETRY_ACK, payload)

    def __init__(self, port_is_device=False):
        if not isinstance(port_is_device, bool):
            raise TypeError("port_is_device must be bool")
        self.port_is_device = port_is_device

    def decode_hdr_crd(self, hdr_crd):
        """Decode CTL-04 hdr_crd[11:0] = {RspCrd, DataCrd, ReqCrd}."""
        _check_uint("hdr_crd", hdr_crd, 12)
        rsp_crd = (hdr_crd >> 8) & 0xF
        data_crd = (hdr_crd >> 4) & 0xF
        req_crd = hdr_crd & 0xF
        reserved = rsp_crd if self.port_is_device else req_crd
        if reserved != 0:
            reserved_name = "RspCrd" if self.port_is_device else "ReqCrd"
            raise ValueError(reserved_name + " is reserved for this port and must be zero")
        for name, code in (("ReqCrd", req_crd), ("DataCrd", data_crd),
                           ("RspCrd", rsp_crd)):
            if code != 0 and (code & 0x8) == 0:
                raise ValueError(name + " must be zero or have CXL.mem bit 3 set")
        return req_crd, data_crd, rsp_crd

    def build_llcrd(self, llcrd_full_ack, hdr_crd):
        _check_uint("llcrd_full_ack", llcrd_full_ack, 8)
        if hdr_crd is None:
            raise ValueError("hdr_crd[11:0] from CTL-04 is required for LLCRD")
        req_crd, data_crd, rsp_crd = self.decode_hdr_crd(hdr_crd)
        header_ak, payload_ack = self.build_llcrd_ack_fields(llcrd_full_ack)
        return self._make_flit(
            LLCTRL_LLCRD, SUBTYPE_LLCRD_ACK, payload_ack,
            header_ak=header_ak,
            llcrd_credits=(req_crd, data_crd, rsp_crd))

    @staticmethod
    def build_llcrd_ack_fields(llcrd_full_ack):
        """Return (header Ak, payload Ack[7:0]) with payload bit 3 reserved."""
        _check_uint("llcrd_full_ack", llcrd_full_ack, 8)
        header_ak = (llcrd_full_ack >> 3) & 1
        payload_ack = llcrd_full_ack & 0xF7
        return header_ak, payload_ack

    def build_init_param(self, cfg_version, cfg_llr_wrap_local):
        _check_uint("cfg_version", cfg_version, 4)
        if cfg_version != CFG_VERSION_CXL_2_PLUS:
            raise ValueError("cfg_version must be 0010b for this CXL 3.0 profile")
        _check_uint("cfg_llr_wrap_local", cfg_llr_wrap_local, 8)
        payload = 0
        payload = set_field(payload, 0, 4, cfg_version)
        payload = set_field(payload, 24, 8, cfg_llr_wrap_local)
        return self._make_flit(LLCTRL_INIT, SUBTYPE_INIT_PARAM, payload)

    def evaluate(self, ctrl_kind, llcrd_full_ack, retry_req_eseq,
                 retry_req_nr, retry_ack_echo, llrb_wrptr, llrb_numfree,
                 llrb_empty, viral_tx_flag, cfg_llr_wrap_local, cfg_version,
                 hdr_crd=None):
        """Evaluate one combinational selection and return a 512-bit integer."""
        _check_uint("ctrl_kind", ctrl_kind, 3)
        _check_uint("llcrd_full_ack", llcrd_full_ack, 8)
        # Validate all interface inputs on every call, even if this kind does
        # not consume a particular field. This mirrors fixed-width RTL ports.
        _check_uint("retry_req_eseq", retry_req_eseq, 8)
        _check_uint("retry_req_nr", retry_req_nr, 10)
        _check_uint("retry_ack_echo", retry_ack_echo, 13)
        _check_uint("llrb_wrptr", llrb_wrptr, 8)
        _check_uint("llrb_numfree", llrb_numfree, 8)
        _check_uint("llrb_empty", llrb_empty, 1)
        _check_uint("viral_tx_flag", viral_tx_flag, 1)
        _check_uint("cfg_llr_wrap_local", cfg_llr_wrap_local, 8)
        _check_uint("cfg_version", cfg_version, 4)
        if cfg_version != CFG_VERSION_CXL_2_PLUS:
            raise ValueError("cfg_version must be 0010b for this CXL 3.0 profile")

        if ctrl_kind == CTRL_RETRY_IDLE:
            result = self.build_retry_idle()
        elif ctrl_kind == CTRL_RETRY_FRAME:
            result = self.build_retry_frame()
        elif ctrl_kind == CTRL_RETRY_REQ:
            result = self.build_retry_req(retry_req_eseq, retry_req_nr)
        elif ctrl_kind == CTRL_RETRY_ACK:
            result = self.build_retry_ack(retry_ack_echo, llrb_empty,
                                          viral_tx_flag, llrb_wrptr,
                                          llrb_numfree)
        elif ctrl_kind == CTRL_LLCRD:
            result = self.build_llcrd(llcrd_full_ack, hdr_crd)
        elif ctrl_kind == CTRL_INIT_PARAM:
            result = self.build_init_param(cfg_version, cfg_llr_wrap_local)
        else:
            result = 0
        return {"ctrl_flit_data": result}
